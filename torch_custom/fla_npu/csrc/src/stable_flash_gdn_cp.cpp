// Stable-ABI adapter for the Flash GDN CP forward operator.
#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"

#include <optional>
#include <stdexcept>
#include <vector>

namespace {

constexpr const char* kSchema_flash_gdn_cp =
    "npu_flash_gdn_cp(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, "
    "Tensor comm_context, int rank, int ranks, int epoch, float scale, int stream, "
    "Tensor? local_cu_seqlens=None, int pre_ranks=-1, int post_ranks=-1) -> Tensor";

torch::stable::Tensor run_npu_flash_gdn_cp(
    torch::stable::Tensor q, torch::stable::Tensor k, torch::stable::Tensor v,
    torch::stable::Tensor gate, torch::stable::Tensor beta, torch::stable::Tensor comm_context,
    int64_t rank, int64_t ranks, int64_t epoch, double scale, int64_t stream,
    std::optional<torch::stable::Tensor> local_cu_seqlens, int64_t pre_ranks, int64_t post_ranks) {
  using namespace fla_npu_stable::stable;
  const auto q_meta = meta_of(q);
  const auto v_meta = meta_of(v);
  constexpr const char* layouts[] = {"BNSD"};
  if (ranks < 2 || rank < 0 || rank >= ranks) {
    throw std::invalid_argument("Invalid CP rank or group size.");
  }
  if (local_cu_seqlens.has_value()) {
    if (pre_ranks < 0 || pre_ranks > rank || post_ranks < 0 || post_ranks >= ranks - rank) {
      throw std::invalid_argument("Invalid packed predecessor or successor count.");
    }
  } else {
    if (pre_ranks != -1 || post_ranks != -1) {
      throw std::invalid_argument("Packed rank counts require local_cu_seqlens.");
    }
    pre_ranks = rank;
    post_ranks = ranks - rank - 1;
  }
  const std::vector<int64_t> pre{pre_ranks}, post{post_ranks};
  const std::optional<torch::stable::Tensor> empty = std::nullopt;
  auto output = allocate_sizes(
      {SIZE_OF(v_meta, 0), SIZE_OF(v_meta, 2), SIZE_OF(v_meta, 1), SIZE_OF(v_meta, 3)}, v_meta.scalar_type, v_meta);
  const TensorMeta unused;
  FLA_STABLE_EXEC(
      "aclnnFlashGdnCpFwd", q_meta, stream,
      nd_tensor(q_meta), nd_tensor(meta_of(k)), nd_tensor(v_meta),
      nd_tensor(meta_of(gate)), nd_tensor(meta_of(beta)),
      nd_optional_tensor(empty), nd_optional_tensor(empty), nd_optional_tensor(local_cu_seqlens),
      int_array(pre), int_array(post), nd_tensor(meta_of(comm_context)),
      scalar(int64_t{0}), scalar(int64_t{0}), scalar(int64_t{1}), scalar(epoch),
      cstr(layouts, 0), scalar(scale), scalar(true), scalar(false), scalar(true), scalar(false), scalar(false), scalar(false),
      nd_logical_out_tensor(meta_of(output)), nd_out_tensor(unused), nd_out_tensor(unused), nd_out_tensor(unused),
      nd_out_tensor(unused), nd_out_tensor(unused), nd_out_tensor(unused), nd_out_tensor(unused), nd_out_tensor(unused),
      nd_out_tensor(unused), nd_out_tensor(unused), nd_out_tensor(unused));
  return output;
}
}

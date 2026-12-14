// SPDX-License-Identifier: BSD-3-Clause
#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"
#include <optional>
#include <tuple>

namespace {
using torch::stable::Tensor;
using namespace fla_npu_stable::stable;
constexpr const char* kKcpLayouts[] = {"BSND","BNSD","TND","NTD"};
constexpr const char* kSchema_flash_kda_cp_fwd =
    "npu_flash_kda_cp_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor? a_log, Tensor? bias, "
    "Tensor offsets, Tensor pre, Tensor post, Tensor comm, int partition, int front, int exchange, int epoch, "
    "int layout, float scale, float lower, bool state_v_first, bool safe_gate, bool activate, bool norm, "
    "bool sigmoid, bool disable_recompute, "
    "Tensor out, Tensor? final_state, Tensor? h0, Tensor? aqk, Tensor? akk, Tensor? gk, Tensor? w, Tensor? qg, Tensor? kg, Tensor? v_new, Tensor? h, Tensor? q_hat, Tensor? k_hat, Tensor? q_rstd, Tensor? k_rstd, Tensor? beta_eff, int stream) -> Tensor";
Tensor run_npu_flash_kda_cp_fwd(
    Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, std::optional<Tensor> a_log, std::optional<Tensor> bias,
    Tensor offsets, Tensor pre, Tensor post, Tensor comm, int64_t partition, int64_t front, int64_t exchange,
    int64_t epoch, int64_t layout, double scale, double lower, bool state_v_first, bool safe_gate,
    bool activate, bool norm, bool sigmoid, bool disable_recompute,
    Tensor out,
    std::optional<Tensor> final_state,
    std::optional<Tensor> h0,
    std::optional<Tensor> aqk,
    std::optional<Tensor> akk,
    std::optional<Tensor> gk,
    std::optional<Tensor> w,
    std::optional<Tensor> qg,
    std::optional<Tensor> kg,
    std::optional<Tensor> v_new,
    std::optional<Tensor> h,
    std::optional<Tensor> q_hat,
    std::optional<Tensor> k_hat,
    std::optional<Tensor> q_rstd,
    std::optional<Tensor> k_rstd,
    std::optional<Tensor> beta_eff, int64_t stream) {
  auto q_meta = meta_of(q);
  const auto pre_list = int_values(pre);
  const auto post_list = int_values(post);
  const auto out_slot = [](const std::optional<Tensor>& t) {
    return t ? nd_logical_out_tensor(meta_of(*t)) : out_tensor(TensorMeta());
  };
  FLA_STABLE_EXEC("aclnnFlashKdaCpFwd", q_meta, stream, nd_tensor(q_meta),
      nd_tensor(meta_of(k)), nd_tensor(meta_of(v)), nd_tensor(meta_of(g)), nd_tensor(meta_of(beta)),
      optional_tensor(a_log), optional_tensor(bias), nd_tensor(meta_of(offsets)), int_array(pre_list),
      int_array(post_list), nd_tensor(meta_of(comm)), scalar(partition), scalar(front), scalar(exchange),
      scalar(epoch), cstr(kKcpLayouts,layout), scalar(scale), scalar(lower), scalar(state_v_first),
      scalar(safe_gate), scalar(activate), scalar(norm), scalar(sigmoid), scalar(disable_recompute),
      out_slot(out), out_slot(final_state), out_slot(h0), out_slot(aqk), out_slot(akk), out_slot(gk), out_slot(w), out_slot(qg), out_slot(kg), out_slot(v_new), out_slot(h), out_slot(q_hat), out_slot(k_hat), out_slot(q_rstd), out_slot(k_rstd), out_slot(beta_eff));
  return out;
}
}  // namespace

#include <algorithm>
#include <array>
#include <initializer_list>
#include <unordered_map>
#include <thread>
#include <limits>

// Same-partition prediction, bounded to one unlaunched plan per session.
// No tensor storage, stream or previous executor can be reused for submission.
namespace {
// The boxed schema passes one owning handle for each Tensor argument.
// Scope them to this dispatch. No shares, reshapes or borrowed pointers
// are carried into the next call.
struct KcpDropHandle {
  void operator()(AtenTensorHandle handle) const noexcept {
    // A failing destructor must not throw, especially after launch.
    const auto rc = aoti_torch_delete_tensor_object(handle);
    if (rc != AOTI_TORCH_SUCCESS)
      std::fprintf(stderr, "CP tensor release failed rc=%d\n", static_cast<int>(rc));
  }
};
using KcpHandle = std::unique_ptr<std::remove_pointer_t<AtenTensorHandle>, KcpDropHandle>;
using KcpViews = std::array<const TensorMeta*,9>;
struct KcpPredict {
  using Mark = int (*)(aclOpExecutor*);
  using Replace = int (*)(aclOpExecutor*, size_t, aclTensor*, void*);
  void* query;
  LaunchFn launch;
  Mark manage;
  Mark release;
  Replace put;
  Replace write;
  KcpPredict() {
    auto& rt = fla_npu_stable::Runtime::instance();
    query = rt.symbol("aclnnFlashKdaCpFwdGetWorkspaceSize");
    launch = reinterpret_cast<LaunchFn>(rt.symbol("aclnnFlashKdaCpFwd"));
    manage = reinterpret_cast<Mark>(rt.symbol("aclSetAclOpExecutorRepeatable"));
    release = reinterpret_cast<Mark>(rt.symbol("aclDestroyAclOpExecutor"));
    put = reinterpret_cast<Replace>(rt.symbol("aclSetInputTensorAddr"));
    write = reinterpret_cast<Replace>(rt.symbol("aclSetOutputTensorAddr"));
  }
};
struct KcpStamp {
  int64_t pre,post,exchange,epoch,stream;
  double scale,lower;
  bool operator==(const KcpStamp& b) const {
    return pre==b.pre && post==b.post && exchange==b.exchange && epoch==b.epoch
        && stream==b.stream && scale==b.scale && lower==b.lower;
  }
};
struct KcpPending {
  KcpStamp tag;
  std::array<TensorMeta,9> meta;
  std::array<std::optional<AclTensorView>,9> args;
  std::optional<AclIntArrayView> before,after;
  KcpPredict& api;
  aclOpExecutor* exec=nullptr;
  uint64_t size=0;
  int& retire_status;
  bool owned=false;

  static void check(int rc, const char* op) {
    if (rc) throw std::runtime_error(std::string("CP prediction ") + op + " rc=" + std::to_string(rc) +
          " " + fla_npu_stable::Runtime::instance().recent_error_message());
  }
  KcpPending(KcpPredict& methods,const KcpViews& view,KcpStamp step,int& status)
      :tag(step),api(methods),retire_status(status) {
    for (unsigned i=0;i<args.size();++i) {
      meta[i]=*view[i];
      meta[i].data=nullptr;
    }
  }
  KcpPending(const KcpPending&)=delete;
  // The executor is single-use, even on a hit. Only the host object and
  // its address-free shape vectors survive. Destroy in dependency order.
  void retire() noexcept {
    if (owned) {
      int rc=api.release(exec);
      if (rc && !retire_status) retire_status=rc;
      owned=false;
    }
    exec=nullptr;
    size=0;
  }
  ~KcpPending() { retire(); }

  bool reset_after_launch() noexcept {
    retire();
    for (auto& arg:args) arg.reset();
    after.reset();
    before.reset();
    return retire_status==0;
  }
  void prepare() {
    before.emplace(std::vector<int64_t>{tag.pre});
    after.emplace(std::vector<int64_t>{tag.post});
    for (unsigned i=0;i<args.size();++i)
      args[i].emplace(meta[i],kAclFormatNd,i!=5);
    auto tensor_at=[&](int i){return scalar(args[i]->get());};
    const auto zero = scalar(static_cast<aclTensor*>(nullptr));
    const auto collect=[&](const auto&... values){
      auto params=std::forward_as_tuple(values...);
      return fla_npu_stable::stable::detail::call_get_workspace(api.query,params,
          std::index_sequence_for<decltype(values)...>{},&size,&exec);
    };
    const int rc=collect(tensor_at(0),tensor_at(1),tensor_at(2),tensor_at(3),tensor_at(4),
        tensor_at(5),zero,tensor_at(6),scalar(before->get()),scalar(after->get()),tensor_at(7),
        scalar(int64_t{0}),scalar(int64_t{0}),scalar(tag.exchange),scalar(tag.epoch),
        cstr(kKcpLayouts,1),scalar(tag.scale),scalar(tag.lower),scalar(false),scalar(true),
        scalar(true),scalar(true),scalar(true),scalar(false),tensor_at(8),
        zero,zero,zero,zero,zero,zero,zero,zero,zero,zero,zero,zero,zero,zero,zero);
    if (rc) {exec=nullptr;check(rc,"query");}
    check(api.manage(exec),"manage");
    owned=true;
    if (size>static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
      throw std::overflow_error("invalid workspace");
  }
  bool matches(const KcpViews& v, const KcpStamp& req) const {
    if (!(tag==req)) return false;
    for(unsigned i=0;i<v.size();++i){
      const auto& m=meta[i];
      const auto& x=*v[i];
      if (m.defined!=x.defined || m.contiguous!=x.contiguous || m.ndim!=x.ndim ||
          m.scalar_type!=x.scalar_type || m.device_type!=x.device_type || m.device_index!=x.device_index ||
          m.storage_offset!=x.storage_offset || m.storage_numel!=x.storage_numel ||
          m.sizes!=x.sizes || m.strides!=x.strides) return false;
    }
    return true;
  }
  void bind(const KcpViews& v) {
    // The public call puts the window first and retains an empty bias at 7.
    constexpr size_t input[]={1,2,3,4,5,6,8,0};
    for (unsigned i=0;i<8;++i) check(api.put(exec,input[i],args[i]->get(),v[i]->data),"input");
    check(api.write(exec,0,args[8]->get(),v[8]->data),"output");
  }
  void submit(const KcpViews& v) {
    KcpHandle workspace;
    void* data=nullptr;
    if (size) {
      const int64_t extent = static_cast<int64_t>(size);
      const int64_t stride = 1;
      AtenTensorHandle raw = nullptr;
      constexpr int32_t byte_type = at_shim::kByte;
      TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(
          1, &extent, &stride, byte_type, v[0]->device_type, v[0]->device_index, &raw));
      workspace.reset(raw);
      TORCH_ERROR_CODE_CHECK(aoti_torch_get_data_ptr(workspace.get(),&data));
    }
    check(api.launch(data,size,exec,reinterpret_cast<void*>(tag.stream)),"launch");
  }
};

// Keyed by the live, unique communication tensor storage. The Python session
// owns it until close. Its lock prevents close racing with a matching forward.
struct KcpSlot {
  KcpPredict api;
  int error=0;
  bool disabled=false;
  std::thread::id owner=std::this_thread::get_id();
  std::unique_ptr<KcpPending> next;
};
std::mutex kcp_mu;
std::unordered_map<void*,std::shared_ptr<KcpSlot>> kcp_slots;
std::shared_ptr<KcpSlot> lookup_kcp(void* key) {
  std::lock_guard<std::mutex> hold(kcp_mu);
  auto it=kcp_slots.find(key);
  if (it==kcp_slots.end() || it->second->owner!=std::this_thread::get_id()) return {};
  return it->second;
}
void try_kcp(KcpSlot& slot,const KcpViews& v, KcpStamp tag, bool& submitted,
             std::unique_ptr<KcpPending>& reusable) {
  auto prior=std::move(slot.next);
  if (slot.disabled || slot.error) return;
  for (const auto* x:v)
    if (x->storage_offset || !x->data || (reinterpret_cast<uintptr_t>(x->data)&31)) return;
  if (!prior || !prior->matches(v,tag)) return;
  note_launch_stream(tag.stream);
  fla_npu_stable::stable::detail::check_async_failure();
  try {
    prior->bind(v);
  } catch(const std::exception& e) {
    slot.disabled=true;
    std::fprintf(stderr,"CP prediction disabled before submission: %s\n",e.what());
    return;
  }
  // Never fall back or retry once we reach the actual launch.
  prior->submit(v);
  submitted=true;
  if (prior->reset_after_launch())
    reusable=std::move(prior);
  else
    slot.disabled=true;
}
void prepare_kcp(KcpSlot& slot,const KcpViews& v,KcpStamp tag,
                 std::unique_ptr<KcpPending> next) noexcept {
  if(slot.disabled || slot.error || tag.epoch>=2147483647) return;
  for(const auto* x:v)
    if (x->storage_offset || !x->data || (reinterpret_cast<uintptr_t>(x->data)&31)) return;
  try {
    ++tag.epoch;
    // Reuse only on an exact metadata hit from this very invocation.
    if (next) next->tag=tag;
    else next=std::make_unique<KcpPending>(slot.api,v,tag,slot.error);
    next->prepare();
    slot.next=std::move(next);
  } catch(const std::exception& e) {
    slot.disabled=true;
    std::fprintf(stderr,"CP prediction disabled after submission: %s\n",e.what());
  } catch (...) {
    slot.disabled=true;
    std::fprintf(stderr,"CP prediction disabled after submission\n");
  }
}
} // namespace
extern "C" __attribute__((visibility("default"))) int fla_kcp_prediction_open(void* key) noexcept {
  try {
    if (!key || fla_npu_stable::Runtime::instance().enqueue_enabled()) return 1;
    auto slot=std::make_shared<KcpSlot>();
    std::lock_guard<std::mutex> hold(kcp_mu);
    return kcp_slots.emplace(key,std::move(slot)).second ? 0 : 2;
  } catch(...) {return 3;}
}
extern "C" __attribute__((visibility("default"))) int fla_kcp_prediction_close(void* key) noexcept {
  try {
    std::shared_ptr<KcpSlot> slot;
    {
      std::lock_guard<std::mutex> hold(kcp_mu);
      auto it=kcp_slots.find(key);
      if(it==kcp_slots.end()) return -1;
      slot=std::move(it->second);
      kcp_slots.erase(it);
    }
    slot->next.reset();
    return slot->error;
  } catch(...) {return -2;}
}

namespace {
// Only infer a *candidate* for the very first input of this session.
// Allocate no device memory. A forward still rechecks every property and
// binds every actual address, or discards the unlaunched plan on a miss.
constexpr const char* kSchema_flash_kda_cp_prime =
    "npu_flash_kda_cp_prime(Tensor(a) comm, Tensor offsets, int pre, int post, "
    "int heads, int tokens, int exchange, float scale, float lower, int stream) -> Tensor(a)";
Tensor run_npu_flash_kda_cp_prime(
    Tensor comm, Tensor offsets, int64_t pre, int64_t post, int64_t heads,
    int64_t tokens, int64_t exchange, double scale, double lower, int64_t stream) {
  const auto window = meta_of(comm);
  auto slot = lookup_kcp(window.data);
  if (!slot || slot->next || slot->disabled || slot->error ||
      heads < 1 || heads > 128 || tokens <= 0 || tokens >= (int64_t{1}<<31) ||
      tokens % 64 || pre < 0 || post < 0) return comm;
  try {
    auto shape = [&](int32_t dtype, std::initializer_list<int64_t> dims) {
      TensorMeta m;
      m.defined = true;
      m.device_type = window.device_type;
      m.device_index = window.device_index;
      m.scalar_type = dtype;
      m.sizes = dims;
      m.ndim = static_cast<int64_t>(m.sizes.size());
      m.contiguous = true;
      m.strides.resize(m.ndim);
      int64_t pitch = 1;
      for (int64_t i=m.ndim-1; i>=0; --i) {
        m.strides[i] = pitch;
        pitch *= m.sizes[i];
      }
      m.storage_numel = pitch;
      return m;
    };
    const auto bounds = meta_of(offsets);
    const auto q = shape(at_shim::kBFloat16, {1,heads,tokens,128});
    const auto b = shape(at_shim::kBFloat16, {1,heads,tokens});
    const auto a = shape(at_shim::kFloat, {heads});
    const auto out = shape(at_shim::kBFloat16, {1,tokens,heads,128});
    const KcpViews view = {&q,&q,&q,&q,&b,&a,&bounds,&window,&out};
    KcpStamp first{pre,post,exchange,1,stream,scale,lower};
    auto prediction = std::make_unique<KcpPending>(slot->api,view,first,slot->error);
    prediction->prepare();
    slot->next = std::move(prediction);
  } catch (const std::exception& e) {
    slot->disabled=true;
    std::fprintf(stderr,"CP prediction disabled during initial preparation: %s\n",e.what());
  }
  return comm;
}

// Only reusable host-side shape and stride capacities live between calls.
// Re-read every tensor's metadata, including its storage base and offset.
// A nested dispatch receives an independent bank instead of clobbering the
// outer call's metadata. ACLNN descriptors and workspace stay call-local.
using KcpMetaBank = std::array<TensorMeta, 9>;
thread_local KcpMetaBank kcp_borrowed_meta;
thread_local bool kcp_busy = false;
struct KcpMetaLease {
  std::unique_ptr<KcpMetaBank> private_bank;
  KcpMetaBank& items;
  KcpMetaLease()
      : private_bank(kcp_busy ? std::make_unique<KcpMetaBank>() : nullptr),
        items(private_bank ? *private_bank : kcp_borrowed_meta) {
    kcp_busy = true;
  }
  KcpMetaLease(const KcpMetaLease&) = delete;
  ~KcpMetaLease() {
    if (private_bank) return;
    for (auto& m : items) {
      m.data = nullptr;
      m.defined = false;
      m.sizes.clear();
      m.strides.clear();
    }
    kcp_busy = false;
  }
  const TensorMeta& load(size_t i, const KcpHandle& t) {
    if (!t.get()) throw std::invalid_argument("missing CP tensor");
    fill_meta(t.get(), &items[i]);
    return items[i];
  }
};

constexpr const char* kSchema_flash_kda_cp_bnsd =
    "npu_flash_kda_cp_bnsd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor a_log, "
    "Tensor offsets, Tensor comm, int pre, int post, int heads, int tokens, int exchange, int epoch, "
    "float scale, float lower, int stream) -> Tensor";

constexpr const char* kSchema_flash_kda_cp_bnsd_checked =
    "npu_flash_kda_cp_bnsd_checked(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor a_log, "
    "Tensor offsets, Tensor comm, int pre, int post, int heads, int tokens, int exchange, int epoch, "
    "float scale, float lower, int stream) -> Tensor";


// The nested dispatcher consumes its handle, just as from(Tensor) does.
// Keep each original stack reference alive for metadata and submission.
void kcp_require_ordinary(const KcpHandle& input) {
  if (!input) throw std::invalid_argument("missing CP tensor");
  AtenTensorHandle copy = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_new_tensor_handle(input.get(), &copy));
  StableIValue query = from(copy);
  TORCH_ERROR_CODE_CHECK(aoti_torch_call_dispatcher("npu::get_npu_format", "", &query));
  const auto fmt = to<int64_t>(query);
  if (fmt != 0 && fmt != 2 && fmt != 30 && fmt != 47)
    throw std::invalid_argument("planned CP requires ordinary ND, NCHW, NCDHW or NCL tensor storage");
}
// The inference wrapper has already validated flags and the caller's bound
// stream. Check storage once, in the same pass that supplies the ACLNN views.
template<bool CheckFormat>
KcpHandle run_npu_flash_kda_cp_bnsd(
    const KcpHandle& q, const KcpHandle& k, const KcpHandle& v, const KcpHandle& g,
    const KcpHandle& beta, const KcpHandle& a_log, const KcpHandle& offsets, const KcpHandle& comm,
    int64_t pre, int64_t post, int64_t heads, int64_t tokens, int64_t exchange, int64_t epoch,
    double scale, double lower, int64_t stream) {
  if constexpr (CheckFormat) {
    // The wrapper always checks the session's comm tensor against the
    // active device. Do not call a backend-specific format operator on a
    // foreign or CPU tensor. Keep both the type and ordinal checks here,
    // including after a prediction hit. No device identities are cached.
    if (!comm) throw std::invalid_argument("missing CP window");
    int32_t backend=0, index=0;
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_device_type(comm.get(), &backend));
    TORCH_ERROR_CODE_CHECK(aoti_torch_get_device_index(comm.get(), &index));
    for (const KcpHandle* x : {&q, &k, &v, &g, &beta, &a_log, &offsets}) {
      if (!*x) throw std::invalid_argument("missing CP tensor");
      int32_t type=0, ordinal=0;
      TORCH_ERROR_CODE_CHECK(aoti_torch_get_device_type(x->get(), &type));
      TORCH_ERROR_CODE_CHECK(aoti_torch_get_device_index(x->get(), &ordinal));
      if (type != backend || ordinal != index)
        throw std::invalid_argument("planned CP requires ordinary storage on the session device");
      kcp_require_ordinary(*x);
    }
    kcp_require_ordinary(comm);
  }
  KcpMetaLease lease;
  const auto& window = lease.load(7, comm);
  const auto& bounds = lease.load(6, offsets);
  if (window.scalar_type != at_shim::kLong || window.ndim != 1 || !window.contiguous ||
      bounds.scalar_type != at_shim::kInt || bounds.ndim != 1 || !bounds.contiguous ||
      bounds.device_type != window.device_type || bounds.device_index != window.device_index ||
      heads < 1 || heads > 128 || tokens < 1 || tokens >= (int64_t{1} << 31) || tokens % 64 != 0) {
    throw std::invalid_argument("invalid CP window, offsets or local dimensions");
  }
  const std::initializer_list<int64_t> shape = {1, heads, tokens, 128};
  auto checked = [&](size_t i, const KcpHandle& x, std::initializer_list<int64_t> dims,
                     int32_t dtype) -> const TensorMeta& {
    const auto& m = lease.load(i, x);
    if (!m.contiguous || m.scalar_type != dtype || m.sizes.size() != dims.size() ||
        !std::equal(dims.begin(), dims.end(), m.sizes.begin()) ||
        m.device_type != window.device_type || m.device_index != window.device_index) {
      throw std::invalid_argument("expected contiguous BF16 BNSD inputs, FP32 A_log on session device");
    }
    return m;
  };
  const auto& qm = checked(0, q, shape, at_shim::kBFloat16);
  const auto& km = checked(1, k, shape, at_shim::kBFloat16);
  const auto& vm = checked(2, v, shape, at_shim::kBFloat16);
  const auto& gm = checked(3, g, shape, at_shim::kBFloat16);
  const auto& bm = checked(4, beta, {1, heads, tokens}, at_shim::kBFloat16);
  const auto& am = checked(5, a_log, {heads}, at_shim::kFloat);
  const int64_t sizes[] = {1, tokens, heads, 128};
  const int64_t strides[] = {tokens * heads * 128, heads * 128, 128, 1};
  AtenTensorHandle handle = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(
      4, sizes, strides, qm.scalar_type, qm.device_type, qm.device_index, &handle));
  KcpHandle out(handle);
  const auto& om = lease.load(8, out);
  auto slot=lookup_kcp(window.data);
  const KcpViews inputs={&qm,&km,&vm,&gm,&bm,&am,&bounds,&window,&om};
  const KcpStamp tag={pre,post,exchange,epoch,stream,scale,lower};
  bool submitted=false;
  std::unique_ptr<KcpPending> reusable;
  if(slot) try_kcp(*slot,inputs,tag,submitted,reusable);
  if(!submitted) {
    const auto unused = [] { return out_tensor(TensorMeta()); };
    FLA_STABLE_EXEC("aclnnFlashKdaCpFwd", qm, stream,
        nd_tensor(qm), nd_tensor(km), nd_tensor(vm), nd_tensor(gm), nd_tensor(bm),
        tensor(am), tensor(TensorMeta()), nd_tensor(bounds),
        int_array(std::vector<int64_t>{pre}), int_array(std::vector<int64_t>{post}),
        nd_tensor(window), scalar(int64_t{0}), scalar(int64_t{0}), scalar(exchange), scalar(epoch),
        cstr(kKcpLayouts, 1), scalar(scale), scalar(lower),
        scalar(false), scalar(true), scalar(true), scalar(true), scalar(true), scalar(false),
        nd_logical_out_tensor(om), unused(), unused(), unused(), unused(), unused(),
        unused(), unused(), unused(), unused(), unused(), unused(), unused(), unused(), unused(), unused());
  }
  if(slot) prepare_kcp(*slot,inputs,tag,std::move(reusable));
  return out;
}
// The eight Tensor slots are mandatory and contiguous in this schema.
// Acquire all of them before validation so a rejected call releases them too.
template<bool CheckFormat>
void boxed_kcp_bnsd(StableIValue* stack, uint64_t inputs, uint64_t outputs) {
  if (!stack || inputs != 17 || outputs != 1)
    throw std::invalid_argument("unexpected stable KDA CP BNSD schema");
  std::array<KcpHandle, 8> tensors;
  for (size_t i = 0; i != tensors.size(); ++i)
    tensors[i].reset(to<AtenTensorHandle>(stack[i]));
  KcpHandle out = run_npu_flash_kda_cp_bnsd<CheckFormat>(
      tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5], tensors[6], tensors[7],
      to<int64_t>(stack[8]), to<int64_t>(stack[9]), to<int64_t>(stack[10]),
      to<int64_t>(stack[11]), to<int64_t>(stack[12]), to<int64_t>(stack[13]),
      to<double>(stack[14]), to<double>(stack[15]), to<int64_t>(stack[16]));
  // Output storage was newly allocated here. Transfer exactly one owning
  // handle to the boxed result, after successful conversion.
  stack[0] = from(out.get());
  (void)out.release();
}
}  // namespace

extern "C" __attribute__((visibility("default"))) int fla_kcp_checked_device_v1() noexcept { return 1; }

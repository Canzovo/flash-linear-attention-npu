// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Standalone host test. Compile with plan.cpp and the operator's op_host include path.
#include "plan.h"
#include <cassert>
#include <numeric>
#include <set>
#include <tuple>
#include <vector>

using namespace FlashKdaCp;
using namespace FlashKdaCp::Host;

namespace {
using Decision = std::tuple<int, int, int, PrepPolicy, bool, bool>;

Decision Check(int world, int heads, int tokens, bool packed, int groups, int cutRank = 0)
{
    std::vector<int32_t> pe(world), host(world);
    std::iota(pe.begin(), pe.end(), 0);
    for (int i = 0; i < world; ++i) host[i] = i / 16;
    const auto end = int64_t(world) * tokens;
    std::vector<int64_t> edges{0, end};
    if (packed) edges = {0, 1, tokens + 1, end};
    if (cutRank) edges = {0, int64_t(tokens) * cutRank, end};
    FlashKdaCpShape shape{heads, tokens, static_cast<int32_t>(edges.size()), edges.data()};
    Decision first{};
    for (int rank = 0; rank < world; ++rank) {
        FlashKdaCpTopology topology{world, rank, pe.data(), host.data()};
        Plan plan{};
        assert(BuildPlan(topology, shape, plan, groups));
        const int aux = groups - plan.primary;
        assert(aux >= 0 && aux <= 8 && plan.primary % 2 == 0);
        assert(!aux || plan.primary <= 5 * aux);
        assert((aux == 0) == (plan.split == PrepPolicy::None));
        assert(!plan.UsesMultiRoot() || (plan.route == FLASH_KDA_CP_SCAN && plan.primary % 8 == 0));
        assert(world <= 16 || plan.route == FLASH_KDA_CP_SCAN);
        const bool dual = plan.route == FLASH_KDA_CP_PAIRED || plan.route == FLASH_KDA_CP_COLUMNS;
        assert(plan.ragged == (dual && (packed || tokens % 128 != 0)));
        if (plan.route != FLASH_KDA_CP_SCAN) {
            // Session C1 reuses the two half channels as a single lane.
            const int pieces = plan.meta[2];
            assert(plan.words == HeaderWords + pieces);
            int incoming = 0, outgoing = 0;
            for (int i = 0; i < pieces; ++i) {
                const int *part = plan.meta + 3 + 5 * i;
                assert(part[4] == 0 && plan.meta[HeaderWords + i] == 0);
                assert(part[2] != pe[rank] && part[3] != pe[rank]);
                incoming += part[2] >= 0;
                outgoing += part[3] >= 0;
                if (dual && !plan.ragged) assert((part[1] - part[0]) % 128 == 0);
            }
            assert(incoming <= 1 && outgoing <= 1);
        }
        Decision d{plan.route, plan.primary, plan.localFirst, plan.split, plan.ragged, plan.UsesMultiRoot()};
        if (rank == 0) first = d;
        assert(d == first);
    }
    return first;
}
} // namespace

int main()
{
    {
        Host::Plan plan{};
        plan.route = FLASH_KDA_CP_SCAN;
        plan.meta[2] = 2;
        plan.primary = 24;
        // Outgoing piece first, then last. The terminal piece is private.
        for (int order : {0, 1}) {
            auto* out = plan.meta + 3 + 5 * order;
            auto* end = plan.meta + 3 + 5 * (1 - order);
            end[3] = -1;
            out[0] = 17;
            out[3] = 1;
            for (int n : {8193, 10240, 16385, 32768, 32769, 38913, 49153}) {
                out[1] = out[0] + n;
                assert(plan.OutgoingTokens() == n);
                assert(plan.CacheTokens(24) == (n > 32768 ? 32768 : n));
                plan.primary = 16;
                assert(plan.CacheTokens(24) == n);
                plan.primary = 24;
            }
        }
    }
    const int32_t ids[] = {0, 1}, hosts[] = {0, 0};
    const int64_t edges[] = {0, 256};
    FlashKdaCpTopology topology{2, 0, ids, hosts};
    FlashKdaCpShape shape{32, 128, 2, edges};
    Plan plan{};
    for (int invalid : {0, 18, 22, 26}) assert(!BuildPlan(topology, shape, plan, invalid));
    for (int groups : {20, 24}) {
        std::set<int> selected;
        for (int cp : {2, 4, 8, 16, 32, 64, 128}) {
            for (int heads : {24, 32, 40, 48, 56, 64, 72, 96, 128}) {
                for (int t : {1, 63, 64, 65, 127, 128, 129, 192, 2048, 4097, 8192, 10241, 16385, 65537}) {
                    for (bool packed : {false, true}) {
                        if (packed && t == 1) continue;
                        selected.insert(std::get<1>(Check(cp, heads, t, packed, groups)));
                    }
                }
            }
        }
        // Check coverage across the suite without prescribing the route of any one shape.
        const std::set<int> expected{groups - 8, groups - 6, groups - 4, groups};
        assert(selected == expected);

        // Packed boundaries on rank edges still permit a multi-root scan.
        // Exercise both short and long chains without requiring a specific
        // decision for any individual workload.
        bool recurrence = false, multiRoot = false;
        for (int cut : {4, 5, 6, 7, 9, 10, 11, 12}) {
            for (int heads : {32, 56, 80, 88, 104, 128}) {
                for (int tokens : {1, 63, 128, 191, 255, 640, 1408, 4096, 10241}) {
                    auto d = Check(16, heads, tokens, false, groups, cut);
                    recurrence |= std::get<0>(d) != FLASH_KDA_CP_SCAN;
                    multiRoot |= std::get<5>(d);
                }
            }
        }
        assert(recurrence && multiRoot);
    }
}

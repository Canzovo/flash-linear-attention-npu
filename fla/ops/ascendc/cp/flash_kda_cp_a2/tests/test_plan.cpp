/**
 * Licensed under the BSD 3-Clause License.
 */
// g++ -std=c++17 -O2 -Wall -Wextra -Werror tests/test_plan.cpp -o /tmp/test_plan
#include "../op_host/kda_cp_plan.h"

#include <cstdlib>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <tuple>

namespace {
using namespace kda_cp;
using Cu = std::vector<int64_t>;
using Link = std::tuple<int64_t, Packet, int32_t, int32_t, int32_t>;
using Links = std::map<Link, int32_t>;

size_t plans = 0;
size_t cases = 0;
size_t rejections = 0;
size_t dualH = 0;

void Check(bool condition, const char* expr, int line)
{
    if (!condition) {
        std::cerr << "test_plan.cpp line " << line << " after " << plans << " plans: " << expr << '\n';
        std::exit(EXIT_FAILURE);
    }
}
#define REQUIRE(expr) Check((expr), #expr, __LINE__)

Options Config(int32_t cp, Layout layout)
{
    Options o;
    o.cp = cp;
    o.compatibility = cp == 1;
    o.layout = layout;
    o.hv = 96;
    o.hk = 32;
    for (int32_t i = 0; i < cp; ++i) {
        o.rankToPe.push_back(2 * (cp - i) + 1);
    }
    return o;
}

Plan Build(const Cu& cu, const Options& o)
{
    Plan p;
    std::string error;
    if (!BuildPlan(cu, o, p, error)) {
        std::cerr << error << '\n';
        std::exit(EXIT_FAILURE);
    }
    REQUIRE(error.empty());
    REQUIRE(p.workspaceBytes == 1024 * kKiB + p.groups * 768 * kKiB);
    REQUIRE(p.workspaceBytes <= kPoolLimit && p.arena.usedBytes <= kPoolLimit);
    REQUIRE(p.blockDim == p.groups + o.commGroups && p.blockDim <= o.cores);
    REQUIRE(p.workItems == p.segments.size() * o.hv);
    REQUIRE(p.KeyHead(-1) == -1 && p.KeyHead(o.hv) == -1);
    for (int32_t h = 0; h < o.hv; ++h) {
        REQUIRE(p.KeyHead(h) == h * o.hk / o.hv);
    }
    Work work{};
    REQUIRE(!p.WorkAt(p.workItems, work));
    for (uint64_t i : {uint64_t{0}, p.workItems / 2, p.workItems - 1}) {
        REQUIRE(p.WorkAt(i, work));
        REQUIRE(work.segment == static_cast<int32_t>(i / o.hv));
        REQUIRE(work.valueHead == static_cast<int32_t>(i % o.hv) && work.keyHead == p.KeyHead(work.valueHead));
        REQUIRE(work.group == static_cast<int32_t>(i % p.groups));
        REQUIRE(work.workspaceOffset == kControlBytes + work.group * kGroupBytes);
        REQUIRE(work.workspaceOffset + kGroupBytes <= p.workspaceBytes);
    }
    ++plans;
    return p;
}

void CheckChunks(const Cu& cu, const Plan& p)
{
    int32_t total = 0;
    int32_t index = 0;
    int32_t seg = 0;
    Chunk chunk{};
    REQUIRE(!p.ChunkAt(-1, chunk) && !p.ChunkAt(p.chunks, chunk));
    REQUIRE(p.localCu.size() == p.segments.size() + 1 && p.localCu[0] == 0);
    for (const auto& part : p.parts) {
        const int32_t j = part.side == 0 ? p.rank : 2 * p.cp - p.rank - 1;
        const int64_t begin = static_cast<int64_t>(j) * p.partLength;
        REQUIRE(part.id == j && part.globalBegin == begin);
        REQUIRE(part.firstSegment == seg && part.firstChunk == index);
        REQUIRE(part.numSegments > 0 && part.chunks > 0);
        REQUIRE(part.preConvTokens == begin - cu[p.segments[seg].sequence]);
        REQUIRE(part.pre == (part.preConvTokens + p.partLength - 1) / p.partLength);
        while (total < (part.side + 1) * p.partLength) {
            const auto& s = p.segments.at(seg);
            const int64_t origin = begin + total % p.partLength;
            REQUIRE(cu[s.sequence] <= origin && origin < cu[s.sequence + 1]);
            const int64_t end = std::min(cu[s.sequence + 1], begin + p.partLength);
            REQUIRE(s.part == j && s.side == part.side && s.firstChunk == index);
            REQUIRE(s.token == total && s.length == end - origin);
            REQUIRE(s.chainBegin == cu[s.sequence] / p.partLength);
            REQUIRE(s.chainEnd == (cu[s.sequence + 1] - 1) / p.partLength + 1);
            int32_t expectedPrefix = 0;
            if (s.chainBegin != j && s.chainEnd != j + 1) {
                if (s.route == Route::CutHalf) {
                    expectedPrefix = s.chunks / 2;
                } else if (s.route == Route::CutQuarter) {
                    expectedPrefix = s.chunks / 4;
                }
            }
            REQUIRE(s.prefixChunks == expectedPrefix);
            for (int32_t k = 0; k < s.chunks; ++k) {
                REQUIRE(p.ChunkAt(index++, chunk));
                REQUIRE(chunk.segment == seg && chunk.within == k && chunk.token == total);
                REQUIRE(chunk.globalToken == origin + k * p.bt);
                REQUIRE(chunk.valid == std::min<int64_t>(p.bt, end - chunk.globalToken) && chunk.valid > 0);
                total += chunk.valid;
            }
            REQUIRE(total == s.token + s.length && p.localCu.at(++seg) == total);
        }
        REQUIRE(part.firstSegment + part.numSegments == seg && part.firstChunk + part.chunks == index);
        REQUIRE(part.post == p.segments[seg - 1].chainEnd - 1 - j);
    }
    REQUIRE(total == cu.back() / p.cp && index == p.chunks && seg == static_cast<int32_t>(p.segments.size()));
}

// The oracle starts with the unpartitioned sequences and constructs a breadth-first
// list of logical transfers. It never uses the planner's owner or split helpers.
Links Expected(const Cu& cu, const Options& o, int32_t length)
{
    Links links;
    for (size_t i = 0; i + 1 < cu.size(); ++i) {
        if (cu[i] == cu[i + 1]) {
            continue;
        }
        const int32_t a = static_cast<int32_t>(cu[i] / length);
        const int32_t b = static_cast<int32_t>((cu[i + 1] + length - 1) / length);
        const Route r = o.routes.empty() ? o.route : o.routes[i];
        if (r != Route::Tree || o.cp == 1) {
            for (int32_t j = a; j + 1 < b; ++j) {
                ++links[{i, Packet::RelayH, j, j + 1, 0}];
            }
            continue;
        }
        std::vector<std::tuple<int32_t, int32_t, int32_t>> queue{{a, b, 0}};
        for (size_t k = 0; k < queue.size(); ++k) {
            const auto [first, last, depth] = queue[k];
            if (last > first + 1) {
                const int32_t split = first + (last - first) / 2;
                ++links[{i, Packet::UpF, split - 1, last - 1, depth}];
                ++links[{i, Packet::DownH, last - 1, split - 1, depth}];
                queue.emplace_back(first, split, depth + 1);
                queue.emplace_back(split, last, depth + 1);
            }
        }
    }
    return links;
}

void CheckMailbox(const Plan& p, size_t i)
{
    Mailbox m{};
    const auto& a = p.arena;
    const auto& e = p.edges[i];
    REQUIRE(!p.MailboxAt(i, p.hv, m) && !p.MailboxAt(p.edges.size(), 0, m));
    if (!p.exchange) {
        REQUIRE(p.cp == 1 && !p.MailboxAt(i, 0, m));
        return;
    }
    REQUIRE(a.window > 0 && a.slotBytes % 256 == 0);
    REQUIRE(e.credit == (e.packet == Packet::DownH ? e.depth : a.depth));
    if (e.packet == Packet::DownH && e.rx != a.depth) {
        REQUIRE(e.dst.part == e.chainBegin && e.rx == 0);
        if (e.dst.rank == p.rank) {
            ++dualH;
        }
    } else {
        REQUIRE(e.rx == (e.packet == Packet::UpF ? e.depth : a.depth));
    }
    for (int32_t h : {0, std::min(p.hv - 1, a.window - 1), p.hv - 1}) {
        REQUIRE(p.MailboxAt(i, h, m));
        const uint64_t src = (e.src.side * a.window + h % a.window) * a.slotBytes;
        const uint64_t dst = (e.dst.side * a.window + h % a.window) * a.slotBytes;
        const uint64_t controls = a.slotBytes - 256 * (2 * a.depth + 4);
        REQUIRE(m.generation == h / a.window);
        REQUIRE(m.payloadBytes == (e.packet == Packet::UpF ? 131072 : 65536));
        REQUIRE(m.rx == dst + 131072 * e.rx && m.rx + m.payloadBytes <= dst + controls);
        REQUIRE(m.tx == src + 131072 * a.depth + 65536 && m.tx + m.payloadBytes <= src + controls);
        REQUIRE(m.ready == dst + controls + 256 * e.rx);
        REQUIRE(m.credit == src + controls + 256 * (a.depth + 1 + e.credit));
        REQUIRE(m.ready + 256 <= a.usedBytes && m.credit + 256 <= a.usedBytes);
    }
}

void CheckGroup(const Cu& cu, Options o)
{
    const int32_t sides = o.layout == Layout::Zigzag ? 2 : 1;
    const auto length = static_cast<int32_t>(cu.back() / (sides * o.cp));
    const Links expected = Expected(cu, o, length);
    Links sent;
    Links received;
    using Addresses = std::map<Link, std::array<uint64_t, 5>>;
    Addresses sender;
    Addresses receiver;
    uint64_t pool = 0;
    for (o.rank = 0; o.rank < o.cp; ++o.rank) {
        const Plan p = Build(cu, o);
        REQUIRE(static_cast<int32_t>(p.parts.size()) == sides && p.partLength == length);
        REQUIRE(p.exchange == (!expected.empty() && o.cp > 1));
        REQUIRE(p.exchange == (p.arena.usedBytes != 0));
        if (o.rank == 0) {
            pool = p.arena.usedBytes;
        }
        REQUIRE(pool == p.arena.usedBytes);
        CheckChunks(cu, p);
        std::set<std::pair<int32_t, int32_t>> rx;
        std::set<std::pair<int32_t, int32_t>> credits;
        for (size_t i = 0; i < p.edges.size(); ++i) {
            const auto& e = p.edges[i];
            REQUIRE(e.src.rank == p.rank || e.dst.rank == p.rank);
            for (auto peer : {e.src, e.dst}) {
                REQUIRE(peer.rank == std::min(peer.part, 2 * o.cp - 1 - peer.part));
                REQUIRE(peer.side == (peer.part >= o.cp));
                REQUIRE(peer.pe == o.rankToPe.at(peer.rank));
            }
            const Link link{e.sequence, e.packet, e.src.part, e.dst.part, e.depth};
            Mailbox m{};
            REQUIRE(p.MailboxAt(i, p.hv - 1, m) == p.exchange);
            const std::array<uint64_t, 5> locations{m.tx, m.rx, m.ready, m.credit, m.payloadBytes};
            if (e.src.rank == p.rank) {
                sender.emplace(link, locations);
                ++sent[link];
                REQUIRE(credits.emplace(e.src.side, e.credit).second);
            }
            if (e.dst.rank == p.rank) {
                receiver.emplace(link, locations);
                ++received[link];
                REQUIRE(rx.emplace(e.dst.side, e.rx).second);
            }
            CheckMailbox(p, i);
        }
    }
    REQUIRE(sent == expected && received == expected && sender == receiver);
    ++cases;
}

void Sweep()
{
    for (int32_t cp = 1; cp <= kMaxCp; ++cp) {
        for (auto layout : {Layout::Contiguous, Layout::Zigzag}) {
            Options o = Config(cp, layout);
            const int32_t count = cp * (layout == Layout::Zigzag ? 2 : 1);
            const int32_t n = 131 * count;
            CheckGroup({0, n}, o);
            o.route = Route::CutQuarter;
            CheckGroup({0, 1, n - 1, n}, o);
            o.route = Route::CutHalf;
            CheckGroup({0, n}, o);
            o.bt = 64;
            o.route = Route::Tree;
            CheckGroup({0, n}, o);
            CheckGroup({0, n / 16, 3 * n / 16, 13 * n / 16, n}, o);
            CheckGroup({0, n / 2 - 1, n / 2 + 1, n}, o);
            // A cut inside every interior leaf makes relay/tree collisions repeat.
            for (int32_t parity : {0, 1}) {
                Cu cuts{0};
                o.routes.clear();
                for (int32_t j = 1; j < count; ++j) {
                    cuts.push_back(131 * j + 1);
                }
                cuts.push_back(n);
                for (int32_t j = 0; j < count; ++j) {
                    o.routes.push_back((j + parity) % 2 ? Route::Tree : Route::Relay);
                }
                CheckGroup(cuts, o);
            }
        }
    }
    REQUIRE(dualH > 0);
}

void Boundaries()
{
    Options o = Config(128, Layout::Zigzag);
    o.route = Route::Tree;
    const Cu dense{0, 128 * 16384};
    auto p = Build(dense, o);
    REQUIRE(p.parts[1].id == 255 && p.parts[1].pre == 255 && p.parts[0].post == 255);
    REQUIRE(p.segments[1].chainEnd == 256 && p.parts[1].firstChunk == 256);
    REQUIRE(p.arena.depth == 8 && p.arena.window == 6 && p.arena.usedBytes == 14652 * kKiB);
    REQUIRE(p.workspaceBytes == 16 * 1024 * kKiB);
    o.layout = Layout::Contiguous;
    p = Build(dense, o);
    REQUIRE(p.arena.depth == 7 && p.arena.window == 14 && p.arena.usedBytes == 15295 * kKiB);
    o.arenaBudget = p.arena.slotBytes;
    REQUIRE(Build(dense, o).arena.window == 1);
    o.arenaBudget = kPoolLimit;
    o.route = Route::Relay;
    o.rank = 127;
    const int64_t max = std::numeric_limits<int32_t>::max();
    p = Build({0, max * o.cp}, o);
    Chunk tail{};
    REQUIRE(p.ChunkAt(p.chunks - 1, tail));
    REQUIRE(tail.globalToken + tail.valid == max * o.cp && tail.valid == 31);
    REQUIRE(p.arena.window == 20 && p.arena.usedBytes == 2580 * kKiB);

    o = Config(4, Layout::Contiguous);
    o.rank = 3;
    o.cores = 5;
    o.commGroups = 1;
    o.hv = 3;
    o.hk = 1;
    o.headCapacity = 40;
    p = Build({0, 10, 15, 20}, o);
    REQUIRE(p.exchange && p.edges.empty() && p.arena.window == 20);
    REQUIRE(p.groups == 3 && p.blockDim == 4);
    o.compatibility = true;
    CheckGroup({0, 0, 3, 3, 5, 5, 20, 20}, o);

    o = Config(2, Layout::Contiguous);
    Cu cuts(kIndexBatch + 4);
    std::iota(cuts.begin(), cuts.end(), 0);
    cuts.push_back(cuts.back() * 2);
    p = Build(cuts, o);
    REQUIRE(!p.exchange && p.segments.size() == kIndexBatch + 3 && p.arena.usedBytes == 0);
    std::vector<SegmentIndex> page(kIndexBatch + 1);
    REQUIRE(p.WriteIndices(0, page.data(), page.size()) == kIndexBatch);
    REQUIRE(page[kIndexBatch - 1].firstChunk == static_cast<int32_t>(kIndexBatch - 1));
    REQUIRE(p.WriteIndices(kIndexBatch, page.data(), page.size()) == 3);
    REQUIRE(page[2].token == static_cast<int32_t>(kIndexBatch + 2) && page[2].length == 1);
    REQUIRE(p.WriteIndices(p.segments.size(), page.data(), page.size()) == 0);
}

void Reject(const Cu& cu, const Options& o)
{
    Plan p;
    p.rank = -1;
    std::string error;
    REQUIRE(!BuildPlan(cu, o, p, error));
    REQUIRE(!error.empty() && p.rank == -1);
    ++rejections;
}

void NegativeCases()
{
    const auto valid = Config(2, Layout::Contiguous);
    const int64_t huge = std::numeric_limits<int64_t>::max();
    for (const Cu& cu : {Cu{}, Cu{0}, Cu{0, 0}, Cu{1, 2}, Cu{0, -1, 2}, Cu{0, 1, 1, 2}, Cu{0, 3},
                         Cu{0, 7, 4, 10}, Cu{0, huge, 2}, Cu{0, int64_t{1} << 32}}) {
        Reject(cu, valid);
    }
    auto bad = [&](auto member, auto value) {
        auto o = valid;
        o.*member = value;
        Reject({0, 2}, o);
    };
    bad(&Options::cp, 1);
    bad(&Options::cp, 129);
    bad(&Options::rank, -1);
    bad(&Options::rank, 2);
    bad(&Options::bt, 16);
    bad(&Options::layout, Layout::Zigzag);
    bad(&Options::layout, static_cast<Layout>(9));
    bad(&Options::hk, 0);
    bad(&Options::hk, 7);
    bad(&Options::hv, 129);
    bad(&Options::headCapacity, 95);
    bad(&Options::headCapacity, 129);
    bad(&Options::cores, 0);
    bad(&Options::commGroups, 2);
    bad(&Options::route, static_cast<Route>(42));
    bad(&Options::routes, std::vector<Route>{Route::Tree, Route::Relay});
    bad(&Options::rankToPe, std::vector<int32_t>{0});
    bad(&Options::rankToPe, std::vector<int32_t>{2, 2});
    bad(&Options::rankToPe, std::vector<int32_t>{-1, 0});
    bad(&Options::arenaBudget, uint64_t{1});
    auto o = valid;
    o.bt = 64;
    o.nativeOutOnly = false;
    Reject({0, 2}, o);
    o.compatibility = true;
    REQUIRE(Build({0, 2}, o).bt == 64);
}
} // namespace

int main()
{
    NegativeCases();
    Boundaries();
    Sweep();
    std::cout << "PASS " << cases << " groups, " << plans << " rank plans, " << dualH
              << " dual-H remaps, " << rejections << " rejected inputs\n";
}

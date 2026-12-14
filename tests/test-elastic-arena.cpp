// Round B of the Basalt port on the CPU: the arenas of src/llama-elastic.h against a fake driver, and the MoE cache's
// residency table giving its first slots to the elastic KV and taking them back (src/llama-moe-cache-lru.h).
//  - Basalt's KvArena (decode/kv_arena.cpp): the bytes a cell count needs (whole pages, whole granules), maps split on
//    the 16,384-cell grid so a release gives back what a grow took, the cells backed in every array, a refused map;
//  - Basalt's segmented arena (core/expert_cache.cpp), mirrored: the segment layout (granule-sized over the front,
//    about `head` bytes after, laid from the end), growing to a slot count or a byte budget, slots_after_shrink,
//    seg_start_below, a shrink, a refused map that leaves the mapped segments a suffix;
//  - the table: retire (the experts of the slots that go leave the cache), restore, put, the misses never taking a
//    retired slot, a loan's refill skipping a retired slot.
// The fake driver checks every call: granule-aligned ranges, no overlap, and an unmap of exactly a range it mapped.
// Expected figures are worked out by hand from the rules. Fork addition. Written by an AI agent (Claude Opus 5.5).

#include "../src/llama-elastic.h"
#include "../src/llama-moe-cache-lru.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

using llama_moe::moe_cache_lru;
namespace llama_moe_loan = llama_moe::loan;

static int g_failures = 0;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); g_failures++; } } while (0)

static constexpr size_t G = 2u << 20; // the granule

// the fake driver: the ranges mapped in each buffer, and a budget of bytes past which a map is refused (out of memory)
struct fake_driver {
    std::map<ggml_backend_buffer_t, std::map<size_t, size_t>> ranges; // buffer -> off -> bytes
    size_t total  = 0;
    size_t budget = SIZE_MAX;
    int    n_bad  = 0;
};
static fake_driver g_drv;

static size_t fake_granularity(ggml_backend_buffer_type_t) { return G; }

static bool fake_map(ggml_backend_buffer_t buf, size_t off, size_t bytes, bool * oom) {
    if (oom != nullptr) {
        *oom = false;
    }
    if (bytes == 0 || off % G != 0 || bytes % G != 0) {
        g_drv.n_bad++;
        return false;
    }
    auto & r = g_drv.ranges[buf];
    for (const auto & [o, b] : r) {
        if (off < o + b && o < off + bytes) {
            g_drv.n_bad++; // overlap
            return false;
        }
    }
    if (g_drv.total + bytes > g_drv.budget) {
        if (oom != nullptr) {
            *oom = true;
        }
        return false;
    }
    r[off] = bytes;
    g_drv.total += bytes;
    return true;
}

static size_t fake_unmap(ggml_backend_buffer_t buf, size_t off, size_t bytes) {
    auto & r = g_drv.ranges[buf];
    auto it = r.find(off);
    if (it == r.end() || it->second != bytes) {
        g_drv.n_bad++; // not a range mapped whole
        return 0;
    }
    r.erase(it);
    g_drv.total -= bytes;
    return bytes;
}

static size_t fake_mapped(ggml_backend_buffer_t buf) {
    size_t n = 0;
    for (const auto & [o, b] : g_drv.ranges[buf]) {
        n += b;
    }
    return n;
}

static llama_elastic_api make_api() {
    llama_elastic_api api;
    api.granularity = fake_granularity;
    api.alloc       = nullptr;
    api.map         = fake_map;
    api.unmap       = fake_unmap;
    api.mapped      = fake_mapped;
    return api;
}

// a small host buffer stands for an elastic buffer: the fake driver only uses its handle
static ggml_backend_buffer_t handle() {
    return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 64);
}

// the bytes mapped in buf are exactly [lo, hi)
static bool mapped_exactly(ggml_backend_buffer_t buf, size_t lo, size_t hi) {
    size_t at = lo;
    for (const auto & [o, b] : g_drv.ranges[buf]) {
        if (o != at) {
            return false;
        }
        at = o + b;
    }
    return at == hi || (lo == hi && g_drv.ranges[buf].empty());
}

// two K/V arrays of 512 pages of 256 cells, 544 bytes a cell (q8_0, 512 values a row): 139,264 bytes a page
static void test_kv_arena() {
    g_drv = fake_driver();
    const llama_elastic_api api = make_api();
    llama_kv_arena ar;
    ar.api   = &api;
    ar.gran  = G;
    ar.pages = 512;
    const size_t P = 256*544;
    for (int i = 0; i < 2; ++i) {
        llama_kv_arena::array a;
        a.buf.reset(handle());
        a.page_bytes = P;
        a.reserved   = (512*P + G - 1)/G*G;
        ar.arrays.push_back(std::move(a));
    }
    CHECK(ar.max_cells() == 131072);
    CHECK(ar.arrays[0].reserved == 34*G);

    // 32,768 cells: 128 pages = 8.5 granules, 9; split at the 16,384-cell line (64 pages = 4.25 granules, 5)
    std::string err;
    CHECK(ar.need(ar.arrays[0], 32768) == 9*G);
    CHECK(ar.grow_bytes(32768) == 18*G);
    CHECK(ar.map(32768, err));
    CHECK(ar.arrays[0].extents.size() == 2);
    CHECK(ar.arrays[0].extents.size() == 2 && ar.arrays[0].extents[0].bytes == 5*G && ar.arrays[0].extents[1].off == 5*G);
    CHECK(ar.cells() == 135*256); // 9 granules hold 135 whole pages
    CHECK(ar.mapped_bytes() == 18*G);
    CHECK(mapped_exactly(ar.arrays[1].buf.get(), 0, 9*G));

    // a grow step to 49,152 cells: 192 pages = 12.75 granules, 13; one more extent
    CHECK(ar.bytes_for(49152) == 26*G);
    CHECK(ar.grow_bytes(49152) == 8*G);
    CHECK(ar.map(49152, err));
    CHECK(ar.arrays[0].extents.size() == 3);
    CHECK(ar.cells() == 195*256);

    // a release to 32,768 gives back exactly that extent; to 0, everything
    CHECK(ar.unmap(32768, err));
    CHECK(ar.cells() == 135*256 && ar.mapped_bytes() == 18*G);
    CHECK(ar.unmap(16384, err));
    CHECK(ar.cells() == 75*256 && ar.mapped_bytes() == 10*G);
    CHECK(ar.unmap(0, err));
    CHECK(ar.cells() == 0 && g_drv.total == 0);

    // one cell: a granule, 15 pages
    CHECK(ar.map(1, err));
    CHECK(ar.cells() == 15*256);
    CHECK(ar.unmap(0, err));

    // the whole context, capped at the reserved range
    CHECK(ar.need(ar.arrays[0], 1 << 30) == 34*G);
    CHECK(ar.map(131072, err));
    CHECK(ar.cells() == 131072);
    CHECK(ar.unmap(0, err));

    // a refused map: the first array maps 32,768 cells, the second only its first extent; the cells backed are those
    // of the shorter one, and what was mapped stays
    g_drv.budget = 9*G + 5*G;
    bool oom = false;
    err.clear();
    CHECK(!ar.map(32768, err, &oom));
    CHECK(oom && !err.empty());
    CHECK(ar.cells() == 75*256);
    CHECK(g_drv.total == 14*G);
    g_drv.budget = SIZE_MAX;
    CHECK(ar.map(32768, err));
    CHECK(ar.cells() == 135*256);
    CHECK(ar.unmap(0, err));
    CHECK(g_drv.n_bad == 0);
}

// the cache's two banks of 100 slots (rows of 860 and 430 KiB) and three rows past the slots
static void test_segments() {
    g_drv = fake_driver();
    const llama_elastic_api api = make_api();
    llama_elastic_arena ar;
    ar.api     = &api;
    ar.gran    = G;
    ar.n_slots = 100;
    const size_t R0 = 880640;
    const size_t R1 = 440320;
    ar.banks.push_back({ handle(), R0, (103*R0 + G - 1)/G*G });
    ar.banks.push_back({ handle(), R1, (103*R1 + G - 1)/G*G });
    CHECK(ar.banks[0].reserved == 44*G && ar.banks[1].reserved == 22*G);

    // front of 20 slots in granule-sized segments (3 slots of the larger row), then 6-slot segments laid from the end
    ar.layout(20, 8u << 20);
    const std::vector<int64_t> want = { 0, 3, 6, 9, 12, 15, 18, 20, 22, 28, 34, 40, 46, 52, 58, 64, 70, 76, 82, 88, 94, 100 };
    CHECK(ar.seg_slot == want);
    CHECK(ar.n_seg() == 21);
    CHECK(ar.first == ar.n_seg() && ar.live() == 0 && ar.mapped_bytes() == 0);
    for (size_t b = 0; b < 2; ++b) {
        for (int64_t k = 0; k < ar.n_seg(); ++k) {
            CHECK(ar.bank_at(b, k) <= ar.bank_at(b, k + 1));
            CHECK(ar.bank_at(b, k) % G == 0);
        }
        CHECK(ar.bank_at(b, ar.n_seg()) == ar.banks[b].reserved);
    }
    CHECK(ar.full_bytes() == 66*G);

    // the last segment (it holds the rows past the slots), then the floor of 40 slots
    std::string err;
    CHECK(ar.grow(ar.seg_bytes(ar.n_seg() - 1), err));
    CHECK(ar.first == 20 && ar.live() == 6);
    CHECK(ar.mapped_bytes() == ar.seg_bytes(20));
    CHECK(ar.grow_slots(40, err));
    CHECK(ar.first == 14 && ar.live() == 42);
    for (size_t b = 0; b < 2; ++b) {
        CHECK(mapped_exactly(ar.banks[b].buf, ar.bank_at(b, 14), ar.banks[b].reserved));
    }
    CHECK(ar.mapped_bytes() == g_drv.total);
    CHECK(ar.after(13) == ar.mapped_bytes());

    // keeping the bytes after segment 14 drops segment 14 only
    CHECK(ar.slots_after_shrink((int64_t) ar.mapped_bytes()) == 42);
    CHECK(ar.slots_after_shrink((int64_t) ar.after(14)) == 36);
    CHECK(ar.slots_after_shrink(0) == 0);
    CHECK(ar.seg_start_below((int64_t) ar.mapped_bytes()) == (int64_t) ar.after(14));
    CHECK(ar.seg_start_below((int64_t) ar.after(14)) == (int64_t) ar.after(15));
    CHECK(ar.seg_start_below(0) == -1);
    CHECK(ar.shrink((int64_t) ar.after(14), err));
    CHECK(ar.first == 15 && ar.live() == 36);
    for (size_t b = 0; b < 2; ++b) {
        CHECK(mapped_exactly(ar.banks[b].buf, ar.bank_at(b, 15), ar.banks[b].reserved));
    }

    // a budget: segments are mapped while the mapped bytes stay within it
    const size_t two_more = ar.mapped_bytes() + ar.seg_bytes(14) + ar.seg_bytes(13);
    CHECK(ar.grow(two_more + ar.seg_bytes(12) - 1, err));
    CHECK(ar.first == 13 && ar.live() == 48);

    // a refused map of the second bank: the first bank's part of that segment goes back, the suffix stays
    g_drv.budget = g_drv.total + (ar.bank_at(0, 13) - ar.bank_at(0, 12));
    bool oom = false;
    CHECK(!ar.grow(ar.full_bytes(), err, &oom));
    CHECK(oom && ar.first == 13);
    for (size_t b = 0; b < 2; ++b) {
        CHECK(mapped_exactly(ar.banks[b].buf, ar.bank_at(b, 13), ar.banks[b].reserved));
    }
    g_drv.budget = SIZE_MAX;

    // everything, then nothing
    CHECK(ar.grow(ar.full_bytes(), err));
    CHECK(ar.first == 0 && ar.live() == 100 && ar.mapped_bytes() == ar.full_bytes());
    CHECK(ar.shrink(0, err));
    CHECK(ar.first == ar.n_seg() && ar.live() == 0 && g_drv.total == 0);
    CHECK(g_drv.n_bad == 0);

    // no front: the head segments cover all the slots
    ar.layout(0, 8u << 20);
    CHECK(ar.seg_slot.front() == 0 && ar.seg_slot.back() == 100 && ar.seg_slot[1] == 4);
    for (const auto & b : ar.banks) {
        ggml_backend_buffer_free(b.buf);
    }
}

// one layer of n_expert experts in n_slots slots, warm-started with experts 0..n_place-1 in slots 0..n_place-1
struct table {
    moe_cache_lru lru;
    std::vector<int32_t> map;

    table(int32_t n_expert, int32_t n_slots, int32_t n_place) {
        lru.init(1, n_expert, n_slots);
        map.assign(n_expert, lru.empty);
        lru.slot_map[0] = map.data();
        for (int32_t e = 0; e < n_place; ++e) {
            CHECK(lru.place(lru.make_key(0, e), 0.01f*(e + 1)) == e);
        }
    }

    // a ubatch of one token that selects expert e
    void select(int32_t e) {
        std::vector<moe_cache_lru::fill> fills, cpu;
        size_t n_hit = 0;
        CHECK(lru.plan(0, &e, 1, 1, 1, 0, [](size_t) { return (size_t) 0; }, fills, cpu, n_hit));
    }
};

static void test_retire_restore() {
    table t(16, 12, 10);
    std::vector<llama_moe_loan::LentEntry> out;
    t.lru.retire(4, out);
    CHECK(out.size() == 4);
    for (int32_t i = 0; i < 4 && i < (int32_t) out.size(); ++i) {
        CHECK(out[i].first == i && out[i].second == i);
        CHECK(t.map[i] == t.lru.empty);
    }
    CHECK(t.lru.n_retired == 4 && t.lru.live() == 8 && t.lru.n_filled == 6);

    // the misses take the empty slots, then the least recently used live one: never a retired slot
    t.select(12);
    t.select(13);
    CHECK(t.map[12] >= 10 && t.map[13] >= 10 && t.map[12] != t.map[13]);
    t.select(14);
    CHECK(t.map[14] >= 4 && t.map[14] < 12);
    CHECK(t.lru.n_filled == 8);

    // two slots back: put fills an empty live slot with an expert not cached, refuses the rest
    t.lru.restore(2);
    CHECK(t.lru.n_retired == 2 && t.lru.live() == 10);
    CHECK(t.lru.put(2, t.lru.make_key(0, 0)));
    CHECK(t.map[0] == 2);
    CHECK(!t.lru.put(3, t.lru.make_key(0, 0))); // cached already
    CHECK(!t.lru.put(1, t.lru.make_key(0, 1))); // retired
    CHECK(!t.lru.put(2, t.lru.make_key(0, 1))); // not empty
    CHECK(t.lru.put(3, t.lru.make_key(0, 1)));
    CHECK(t.lru.n_filled == 10);

    // all slots back, empty at the least recently used end: the next misses take them
    t.lru.restore(0);
    t.select(15);
    CHECK(t.map[15] <= 1);
}

// a loan of the last slots and the retired first ones do not meet: retire and restore below the loan, the refill
// skips a slot retired meanwhile
static void test_retire_with_loan() {
    table t(8, 8, 8);
    std::vector<llama_moe_loan::LentEntry> out;
    t.lru.retire(2, out);
    t.lru.lend(6, 8);
    CHECK(t.lru.n_lent == 2 && t.lru.lent0 == 6);
    t.lru.retire(4, out);
    CHECK(t.lru.n_retired == 4 && out.size() == 4);
    t.lru.restore(3);
    CHECK(t.lru.n_retired == 3);
    t.lru.give_back();
    const auto back = t.lru.refill();
    CHECK(back.size() == 2 && t.map[6] == 6 && t.map[7] == 7);

    table u(8, 8, 8);
    u.lru.lend(5, 8);
    u.lru.give_back();
    u.lru.retire(6, out); // slot 5 came back empty and goes
    const auto back2 = u.lru.refill();
    CHECK(back2.size() == 2);
    CHECK(u.map[5] == u.lru.empty && u.map[6] == 6 && u.map[7] == 7);
    CHECK(u.lru.n_filled == 2);
}

int main() {
    test_kv_arena();
    test_segments();
    test_retire_restore();
    test_retire_with_loan();
    if (g_failures > 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("test-elastic-arena: all checks passed\n");
    return 0;
}

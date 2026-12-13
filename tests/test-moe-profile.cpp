// src/llama-moe-profile: the expert profiles of the MoE cache's warm start (--moe-cache-profile), on buffers built here.
//
//   Basalt v1 and Strata STRP rankings to shares (a full ranking, a partial one, a file with more or fewer layers
//   than the model), the layer-order ranking detected (and a ranking shorter than one layer not), the learned file's
//   round trip and weight clamp, the merge of a session's tokens (weighting, clamping, the weight cap, an empty layer),
//   and the refusals: unknown magic or version, another number of experts, sizes that disagree with the header, an
//   entry out of range, an expert ranked twice, a share outside [0, 1], a negative or non-finite weight, an
//   implausible layer count (before any allocation), a bad model shape
//
// With --file PATH --layers N --experts M --used K it parses a real profile instead and prints what it holds.

#include "../src/llama-moe-profile.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "  FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

struct pair_le { uint16_t l, e; };

static void put(std::vector<uint8_t> & buf, const void * p, size_t n) {
    buf.insert(buf.end(), (const uint8_t *) p, (const uint8_t *) p + n);
}

static void put_u32(std::vector<uint8_t> & buf, uint32_t v) { put(buf, &v, sizeof(v)); }

static void put_pairs(std::vector<uint8_t> & buf, const std::vector<pair_le> & ranked) {
    for (const auto & p : ranked) {
        put(buf, &p.l, 2);
        put(buf, &p.e, 2);
    }
}

// Basalt v1: u32 1, n_layer, n_expert, n, n; the pairs; n x u32 rank (the inverse permutation)
static std::vector<uint8_t> basalt_v1(uint32_t n_layer, uint32_t n_expert, const std::vector<pair_le> & ranked) {
    std::vector<uint8_t> buf;
    const uint32_t n = (uint32_t) ranked.size();
    for (uint32_t v : { 1u, n_layer, n_expert, n, n }) {
        put_u32(buf, v);
    }
    put_pairs(buf, ranked);
    std::vector<uint32_t> rank((size_t) n_layer*n_expert, 0);
    for (uint32_t r = 0; r < n; ++r) {
        const size_t k = (size_t) ranked[r].l*n_expert + ranked[r].e;
        if (k < rank.size()) {
            rank[k] = r;
        }
    }
    put(buf, rank.data(), (size_t) n*sizeof(uint32_t));
    return buf;
}

// Strata STRP: "STRP", u32 1, n_layer, n_expert, slots, n; the pairs; [rank table]
static std::vector<uint8_t> strp(uint32_t version, uint32_t n_layer, uint32_t n_expert, const std::vector<pair_le> & ranked, bool table) {
    std::vector<uint8_t> buf;
    put(buf, "STRP", 4);
    for (uint32_t v : { version, n_layer, n_expert, (uint32_t) ranked.size(), (uint32_t) ranked.size() }) {
        put_u32(buf, v);
    }
    put_pairs(buf, ranked);
    if (table) {
        std::vector<int32_t> rank((size_t) n_layer*n_expert, -1);
        for (size_t r = 0; r < ranked.size(); ++r) {
            rank[(size_t) ranked[r].l*n_expert + ranked[r].e] = (int32_t) r;
        }
        put(buf, rank.data(), rank.size()*sizeof(int32_t));
    }
    return buf;
}

// a ranking of all experts of n_layer x n_expert in a fixed scrambled order (not layer order)
static std::vector<pair_le> scrambled(uint32_t n_layer, uint32_t n_expert) {
    std::vector<pair_le> out;
    const uint32_t n = n_layer*n_expert;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t k = (i*5 + 3) % n; // 5 is coprime with the sizes used here
        out.push_back({ (uint16_t) (k / n_expert), (uint16_t) (k % n_expert) });
    }
    return out;
}

static bool throws(const std::vector<uint8_t> & buf, int32_t n_layer, int32_t n_expert, int32_t n_used, const char * want) {
    llama_moe_profile prof;
    try {
        llama_moe_profile_parse(buf, n_layer, n_expert, n_used, prof);
    } catch (const std::runtime_error & e) {
        if (want != nullptr && strstr(e.what(), want) == nullptr) {
            fprintf(stderr, "  unexpected message: %s (want %s)\n", e.what(), want);
            return false;
        }
        return true;
    }
    return false;
}

static float share(uint32_t r, uint32_t n_all, int32_t n_used, int32_t n_expert) {
    return (float) std::min(1.0, 2.0*((double) n_used/n_expert)*(1.0 - (r + 0.5)/(double) n_all));
}

static void test_basalt_full() {
    const uint32_t nl = 3, ne = 8;
    const int32_t n_used = 2;
    const auto ranked = scrambled(nl, ne);
    llama_moe_profile prof;
    const auto kind = llama_moe_profile_parse(basalt_v1(nl, ne, ranked), nl, ne, n_used, prof);
    CHECK(kind == LLAMA_MOE_PROFILE_RANKING_BASALT, "kind %d", (int) kind);
    CHECK(prof.n_layer == (int32_t) nl && prof.n_expert == (int32_t) ne, "shape %d x %d", prof.n_layer, prof.n_expert);
    for (uint32_t r = 0; r < ranked.size(); ++r) {
        const float got = prof.p[(size_t) ranked[r].l*ne + ranked[r].e];
        CHECK(got == share(r, nl*ne, n_used, ne), "rank %u: %g, want %g", r, got, share(r, nl*ne, n_used, ne));
    }
    for (uint32_t il = 0; il < nl; ++il) {
        CHECK(prof.weight[il] == LLAMA_MOE_PROFILE_RANKING_WEIGHT, "layer %u weight %g", il, prof.weight[il]);
    }
    // the shares fall with the rank and stay in (0, 1]
    for (uint32_t r = 1; r < ranked.size(); ++r) {
        CHECK(prof.p[(size_t) ranked[r].l*ne + ranked[r].e] < prof.p[(size_t) ranked[r - 1].l*ne + ranked[r - 1].e], "not falling at rank %u", r);
    }
    // n_used close to n_expert: the top shares clamp to 1
    llama_moe_profile dense;
    llama_moe_profile_parse(basalt_v1(nl, ne, ranked), nl, ne, 7, dense);
    CHECK(dense.p[(size_t) ranked[0].l*ne + ranked[0].e] == 1.0f, "top share %g, want 1", dense.p[(size_t) ranked[0].l*ne + ranked[0].e]);

    // a model with fewer layers than the file: the extra layers are dropped; with more: the extra layers stay empty
    llama_moe_profile less;
    llama_moe_profile_parse(basalt_v1(nl, ne, ranked), 2, ne, n_used, less);
    CHECK(less.n_layer == 2 && less.p.size() == 2*ne && less.weight.size() == 2, "fewer layers: shape %d", less.n_layer);
    for (uint32_t r = 0; r < ranked.size(); ++r) {
        if (ranked[r].l < 2) {
            CHECK(less.p[(size_t) ranked[r].l*ne + ranked[r].e] == share(r, nl*ne, n_used, ne), "fewer layers: rank %u", r);
        }
    }
    llama_moe_profile more;
    llama_moe_profile_parse(basalt_v1(nl, ne, ranked), 5, ne, n_used, more);
    CHECK(more.n_layer == 5 && more.weight[3] == 0.0 && more.weight[4] == 0.0 && more.weight[2] == LLAMA_MOE_PROFILE_RANKING_WEIGHT,
          "more layers: weights %g %g %g", more.weight[2], more.weight[3], more.weight[4]);
    for (uint32_t e = 0; e < ne; ++e) {
        CHECK(more.p[3*ne + e] == 0.0f && more.p[4*ne + e] == 0.0f, "more layers: layer 3/4 expert %u not empty", e);
    }
}

static void test_strp_partial() {
    const uint32_t nl = 2, ne = 8;
    const int32_t n_used = 2;
    const std::vector<pair_le> ranked = { { 1, 3 }, { 0, 5 }, { 1, 0 } };
    for (bool table : { false, true }) {
        llama_moe_profile prof;
        const auto kind = llama_moe_profile_parse(strp(1, nl, ne, ranked, table), nl, ne, n_used, prof);
        CHECK(kind == LLAMA_MOE_PROFILE_RANKING_STRATA, "kind %d (table %d)", (int) kind, table);
        size_t n_nonzero = 0;
        for (float v : prof.p) {
            n_nonzero += v > 0.0f;
        }
        CHECK(n_nonzero == ranked.size(), "%zu experts with a share, want %zu", n_nonzero, ranked.size());
        for (uint32_t r = 0; r < ranked.size(); ++r) {
            const float got = prof.p[(size_t) ranked[r].l*ne + ranked[r].e];
            CHECK(got == share(r, nl*ne, n_used, ne), "rank %u: %g", r, got);
        }
        CHECK(prof.weight[0] == LLAMA_MOE_PROFILE_RANKING_WEIGHT && prof.weight[1] == LLAMA_MOE_PROFILE_RANKING_WEIGHT, "weights");
    }
}

static void test_layer_order() {
    const uint32_t nl = 2, ne = 4;
    std::vector<pair_le> order;
    for (uint16_t l = 0; l < nl; ++l) {
        for (uint16_t e = 0; e < ne; ++e) {
            order.push_back({ l, e });
        }
    }
    llama_moe_profile prof;
    CHECK(llama_moe_profile_parse(basalt_v1(nl, ne, order), nl, ne, 2, prof) == LLAMA_MOE_PROFILE_LAYER_ORDER, "Basalt layer order not detected");
    CHECK(prof.empty(), "layer order: profile not empty");
    // a partial STRP ranking of at least one layer that starts in layer order is layer order too
    llama_moe_profile prof2;
    const std::vector<pair_le> head(order.begin(), order.begin() + ne);
    CHECK(llama_moe_profile_parse(strp(1, nl, ne, head, false), nl, ne, 2, prof2) == LLAMA_MOE_PROFILE_LAYER_ORDER, "STRP layer order not detected");
    // shorter than one layer: too short to tell, used as a ranking
    llama_moe_profile prof4;
    const std::vector<pair_le> short_head(order.begin(), order.begin() + ne - 1);
    CHECK(llama_moe_profile_parse(strp(1, nl, ne, short_head, false), nl, ne, 2, prof4) == LLAMA_MOE_PROFILE_RANKING_STRATA, "a short ranking taken for layer order");
    CHECK(prof4.p[0] > 0.0f && prof4.n_layer_file == nl, "short ranking: share %g, file layers %lld", prof4.p[0], (long long) prof4.n_layer_file);
    // one swap breaks it
    std::swap(order[1], order[2]);
    llama_moe_profile prof3;
    CHECK(llama_moe_profile_parse(basalt_v1(nl, ne, order), nl, ne, 2, prof3) == LLAMA_MOE_PROFILE_RANKING_BASALT, "a real ranking taken for layer order");
}

static void test_learned_round_trip() {
    llama_moe_profile a;
    a.init(3, 4);
    for (size_t i = 0; i < a.p.size(); ++i) {
        a.p[i] = (float) ((i*37 % 101)/100.0);
    }
    a.weight = { 0.0, 1234.5, LLAMA_MOE_PROFILE_MAX_WEIGHT };
    const std::vector<uint8_t> bytes = llama_moe_profile_serialize(a);
    CHECK(bytes.size() == 16 + 3*sizeof(double) + 12*sizeof(float), "size %zu", bytes.size());
    CHECK(memcmp(bytes.data(), "LMCP", 4) == 0, "magic");
    llama_moe_profile b;
    CHECK(llama_moe_profile_parse(bytes, 3, 4, 2, b) == LLAMA_MOE_PROFILE_LEARNED, "kind");
    CHECK(b.n_layer == 3 && b.n_expert == 4 && b.n_layer_file == 3, "shape");
    CHECK(b.weight == a.weight, "weights differ");
    CHECK(memcmp(b.p.data(), a.p.data(), a.p.size()*sizeof(float)) == 0, "shares differ");
    CHECK(llama_moe_profile_serialize(b) == bytes, "second serialization differs");

    // fewer and more model layers than the file
    llama_moe_profile c;
    llama_moe_profile_parse(bytes, 2, 4, 2, c);
    CHECK(c.n_layer == 2 && c.weight[1] == 1234.5 && memcmp(c.p.data(), a.p.data(), 8*sizeof(float)) == 0, "fewer layers");
    llama_moe_profile d;
    llama_moe_profile_parse(bytes, 4, 4, 2, d);
    CHECK(d.n_layer == 4 && d.weight[3] == 0.0 && d.p[12] == 0.0f && d.p[15] == 0.0f && d.weight[2] == LLAMA_MOE_PROFILE_MAX_WEIGHT, "more layers");
}

static void test_merge() {
    llama_moe_profile prof;
    prof.init(2, 4);
    // an empty layer takes the session's frequencies as they are
    const int64_t picked0[4] = { 10, 0, 5, 20 };
    llama_moe_profile_merge(prof, 0, 20, picked0);
    CHECK(prof.weight[0] == 20.0, "weight %g", prof.weight[0]);
    CHECK(prof.p[0] == 0.5f && prof.p[1] == 0.0f && prof.p[2] == 0.25f && prof.p[3] == 1.0f, "shares %g %g %g %g", prof.p[0], prof.p[1], prof.p[2], prof.p[3]);
    CHECK(prof.weight[1] == 0.0 && prof.p[4] == 0.0f, "layer 1 touched");

    // the lookup-weighted mean: 20 lookups at 0.5 and 60 at 0 give 0.125
    const int64_t picked1[4] = { 0, 60, 0, 0 };
    llama_moe_profile_merge(prof, 0, 60, picked1);
    CHECK(prof.weight[0] == 80.0, "weight %g", prof.weight[0]);
    CHECK(prof.p[0] == 0.125f && prof.p[1] == 0.75f, "shares %g %g", prof.p[0], prof.p[1]);

    // nothing to add, or a layer out of range: no change
    const llama_moe_profile before = prof;
    llama_moe_profile_merge(prof, 0, 0, picked1);
    llama_moe_profile_merge(prof, 2, 10, picked1);
    llama_moe_profile_merge(prof, -1, 10, picked1);
    CHECK(prof.weight == before.weight && prof.p == before.p, "a no-op merge changed the profile");

    // the weight is capped, so later sessions still move the shares
    prof.weight[1] = LLAMA_MOE_PROFILE_MAX_WEIGHT;
    const int64_t picked2[4] = { 1000, 0, 0, 0 };
    llama_moe_profile_merge(prof, 1, 1000, picked2);
    CHECK(prof.weight[1] == LLAMA_MOE_PROFILE_MAX_WEIGHT, "weight %g not capped", prof.weight[1]);
    CHECK(prof.p[4] > 0.0f && prof.p[4] < 0.001f, "share %g", prof.p[4]);

    // more picks than lookups (a lookup of several tokens that select the same expert counts once, but be safe)
    llama_moe_profile q;
    q.init(1, 2);
    const int64_t picked3[2] = { 30, 0 };
    llama_moe_profile_merge(q, 0, 10, picked3);
    CHECK(q.p[0] == 1.0f, "share %g not clamped", q.p[0]);
}

static void test_refusals() {
    const uint32_t nl = 2, ne = 4;
    const auto ranked = scrambled(nl, ne);
    const auto good = basalt_v1(nl, ne, ranked);

    CHECK(throws({}, nl, ne, 2, "unknown format"), "empty buffer");
    auto b = good;
    b[0] = 2;
    CHECK(throws(b, nl, ne, 2, "unknown format"), "Basalt version 2");
    CHECK(throws(good, nl, 8, 2, "another number of experts"), "Basalt expert count");
    b = good;
    b.pop_back();
    CHECK(throws(b, nl, ne, 2, "does not match"), "Basalt truncated rank table");
    b = good;
    b.push_back(0);
    CHECK(throws(b, nl, ne, 2, "does not match"), "Basalt trailing byte");
    b = good;
    b[12] = 7; // n != n_layer*n_expert
    CHECK(throws(b, nl, ne, 2, "does not match"), "Basalt n");
    auto dup = ranked;
    dup[3] = dup[0];
    CHECK(throws(basalt_v1(nl, ne, dup), nl, ne, 2, "ranked twice"), "Basalt duplicate");
    auto oor = ranked;
    oor[2].e = ne;
    CHECK(throws(basalt_v1(nl, ne, oor), nl, ne, 2, "out of range"), "Basalt expert out of range");
    oor = ranked;
    oor[2].l = nl;
    CHECK(throws(basalt_v1(nl, ne, oor), nl, ne, 2, "out of range"), "Basalt layer out of range");

    const std::vector<pair_le> part = { { 1, 3 }, { 0, 1 } };
    CHECK(throws(strp(2, nl, ne, part, false), nl, ne, 2, "STRP version"), "STRP version 2");
    CHECK(throws(strp(1, nl, 8, part, false), nl, ne, 2, "another number of experts"), "STRP expert count");
    auto s = strp(1, nl, ne, part, false);
    s.pop_back();
    CHECK(throws(s, nl, ne, 2, "does not match"), "STRP truncated ranking");
    s = strp(1, nl, ne, part, false);
    const uint32_t too_many = nl*ne + 1;
    memcpy(s.data() + 20, &too_many, 4);
    CHECK(throws(s, nl, ne, 2, "does not match"), "STRP more pairs than experts");

    llama_moe_profile a;
    a.init(nl, ne);
    const auto lmcp = llama_moe_profile_serialize(a);
    auto l = lmcp;
    l[4] = 2;
    CHECK(throws(l, nl, ne, 2, "unknown version"), "LMCP version 2");
    CHECK(throws(lmcp, nl, 8, 2, "another number of experts"), "LMCP expert count");
    l = lmcp;
    l.pop_back();
    CHECK(throws(l, nl, ne, 2, "truncated or too long"), "LMCP truncated");
    l = lmcp;
    l.push_back(0);
    CHECK(throws(l, nl, ne, 2, "truncated or too long"), "LMCP trailing byte");
    a.p[5] = 1.5f;
    CHECK(throws(llama_moe_profile_serialize(a), nl, ne, 2, "outside [0, 1]"), "LMCP share 1.5");
    a.p[5] = NAN;
    CHECK(throws(llama_moe_profile_serialize(a), nl, ne, 2, "outside [0, 1]"), "LMCP NaN share");
    a.p[5] = 0.5f;
    a.weight[1] = -1.0;
    CHECK(throws(llama_moe_profile_serialize(a), nl, ne, 2, "weight"), "LMCP negative weight");
    a.weight[1] = INFINITY;
    CHECK(throws(llama_moe_profile_serialize(a), nl, ne, 2, "weight"), "LMCP infinite weight");
    a.weight[1] = NAN;
    CHECK(throws(llama_moe_profile_serialize(a), nl, ne, 2, "weight"), "LMCP NaN weight");
    // a weight above the cap is clamped to it
    a.weight[1] = 4.0*LLAMA_MOE_PROFILE_MAX_WEIGHT;
    {
        llama_moe_profile c;
        llama_moe_profile_parse(llama_moe_profile_serialize(a), nl, ne, 2, c);
        CHECK(c.weight[1] == LLAMA_MOE_PROFILE_MAX_WEIGHT, "weight %g not clamped", c.weight[1]);
    }
    a.weight[1] = 1.0;

    // an implausible layer count is refused before anything is allocated (a 24-byte file asking for 2^40 bytes)
    std::vector<uint8_t> huge;
    put(huge, "STRP", 4);
    for (uint32_t v : { 1u, 0xFFFFFFFFu, ne, 0u, 0u }) {
        put_u32(huge, v);
    }
    CHECK(throws(huge, nl, ne, 2, "number of layers"), "STRP with 2^32 - 1 layers");
    std::vector<uint8_t> huge_b;
    for (uint32_t v : { 1u, 70000u, ne, 70000u*ne, 70000u*ne }) {
        put_u32(huge_b, v);
    }
    CHECK(throws(huge_b, nl, ne, 2, "number of layers"), "Basalt with 70000 layers");
    auto l0 = lmcp;
    const uint32_t zero = 0;
    memcpy(l0.data() + 8, &zero, 4);
    CHECK(throws(l0, nl, ne, 2, "number of layers"), "LMCP with 0 layers");

    bool bad_shape = false;
    try {
        llama_moe_profile prof;
        llama_moe_profile_parse(good, 0, ne, 2, prof);
    } catch (const std::invalid_argument &) {
        bad_shape = true;
    }
    CHECK(bad_shape, "a model of 0 layers accepted");
}

static int print_file(const char * path, int32_t n_layer, int32_t n_expert, int32_t n_used) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    const std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    llama_moe_profile prof;
    try {
        const auto kind = llama_moe_profile_parse(buf, n_layer, n_expert, n_used, prof);
        printf("%s: %zu bytes, %s\n", path, buf.size(), llama_moe_profile_kind_name(kind));
        if (prof.empty()) {
            return 0;
        }
        for (int32_t il = 0; il < prof.n_layer; ++il) {
            double sum = 0.0;
            float top = 0.0f;
            int32_t top_e = -1;
            int32_t n_nonzero = 0;
            for (int32_t e = 0; e < prof.n_expert; ++e) {
                const float v = prof.p[(size_t) il*prof.n_expert + e];
                sum += v;
                n_nonzero += v > 0.0f;
                if (v > top) {
                    top = v;
                    top_e = e;
                }
            }
            printf("  layer %3d: weight %9.0f, %4d experts with a share, sum %.3f (n_used %d), top expert %d at %.4f\n",
                   il, prof.weight[il], n_nonzero, sum, n_used, top_e, top);
        }
    } catch (const std::exception & e) {
        printf("%s: %s\n", path, e.what());
        return 1;
    }
    return 0;
}

int main(int argc, char ** argv) {
    const char * file = nullptr;
    int32_t n_layer = 0, n_expert = 0, n_used = 8;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--file")) {
            file = argv[i + 1];
        } else if (!strcmp(argv[i], "--layers")) {
            n_layer = atoi(argv[i + 1]);
        } else if (!strcmp(argv[i], "--experts")) {
            n_expert = atoi(argv[i + 1]);
        } else if (!strcmp(argv[i], "--used")) {
            n_used = atoi(argv[i + 1]);
        }
    }
    if (file != nullptr) {
        return print_file(file, n_layer, n_expert, n_used);
    }

    test_basalt_full();
    test_strp_partial();
    test_layer_order();
    test_learned_round_trip();
    test_merge();
    test_refusals();

    if (g_fail) {
        fprintf(stderr, "test-moe-profile: %d check(s) failed\n", g_fail);
        return 1;
    }
    printf("test-moe-profile: all checks passed\n");
    return 0;
}

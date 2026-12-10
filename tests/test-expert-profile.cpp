// common/expert-profile: the reader of Strata's MoE expert profiles (STRP version 1), on files written here.
//
//   valid files with and without the rank table, the layer-order ranking detected (and a real ranking not), the
//   shape check, and the refusals: magic, version, more ranked pairs than slots, a pair out of range, a pair ranked
//   twice, a truncated ranking, a rank table that disagrees, a truncated table, trailing data
//
// With --file PATH [--layers N --experts M] it reads a real profile instead and prints what it holds.

#include "expert-profile.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "  FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

struct pair_le { uint16_t l, e; };

static std::string tmp_path(const char * tag) {
    return (std::filesystem::temp_directory_path() / (std::string("test-expert-profile-") + tag + ".bin")).string();
}

// writes a profile; table: write the rank table built from ranked (corrupt_table: with one entry changed)
static std::string write_profile(const char * tag, const char * magic, uint32_t version, uint32_t n_layer, uint32_t n_expert,
                                 uint32_t slots, const std::vector<pair_le> & ranked, bool table, bool corrupt_table = false,
                                 size_t cut = 0, bool trailing = false) {
    std::vector<uint8_t> buf;
    auto put = [&](const void * p, size_t n) { buf.insert(buf.end(), (const uint8_t *) p, (const uint8_t *) p + n); };
    put(magic, 4);
    const uint32_t hdr[5] = { version, n_layer, n_expert, slots, (uint32_t) ranked.size() };
    put(hdr, sizeof(hdr));
    for (const auto & p : ranked) {
        put(&p.l, 2);
        put(&p.e, 2);
    }
    if (table) {
        std::vector<int32_t> t((size_t) n_layer*n_expert, -1);
        for (size_t i = 0; i < ranked.size(); ++i) {
            if (ranked[i].l < n_layer && ranked[i].e < n_expert) {
                t[(size_t) ranked[i].l*n_expert + ranked[i].e] = (int32_t) i;
            }
        }
        if (corrupt_table) {
            t[0] = 12345;
        }
        put(t.data(), t.size()*4);
    }
    if (trailing) {
        const uint8_t x = 0;
        put(&x, 1);
    }
    if (cut > 0 && cut < buf.size()) {
        buf.resize(buf.size() - cut);
    }
    const std::string path = tmp_path(tag);
    FILE * f = fopen(path.c_str(), "wb");
    fwrite(buf.data(), 1, buf.size(), f);
    fclose(f);
    return path;
}

static bool load(const std::string & path, common_expert_profile & p, std::string & err) {
    const bool ok = common_expert_profile_load(path, p, err);
    std::filesystem::remove(path);
    return ok;
}

static int read_real(const char * path, long n_layer, long n_expert) {
    common_expert_profile p;
    std::string err;
    if (!common_expert_profile_load(path, p, err)) {
        fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    printf("%s: version %u, %u layers x %u experts, %u slots, %zu ranked, rank table %s, layer order %s\n", path,
           p.version, p.n_layer, p.n_expert, p.slots, p.ranked.size(), p.has_table ? "yes" : "no",
           p.is_layer_order() ? "YES (no routing information)" : "no");
    if (n_layer > 0 && !common_expert_profile_check(p, (uint32_t) n_layer, (uint32_t) n_expert, err)) {
        fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    return 0;
}

int main(int argc, char ** argv) {
    const char * file = nullptr;
    long n_layer = 0, n_expert = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--file") == 0 && i + 1 < argc) {
            file = argv[++i];
        } else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            n_layer = atol(argv[++i]);
        } else if (strcmp(argv[i], "--experts") == 0 && i + 1 < argc) {
            n_expert = atol(argv[++i]);
        }
    }
    if (file) {
        return read_real(file, n_layer, n_expert);
    }

    const uint32_t L = 3, E = 4;
    std::vector<pair_le> order, hot;
    for (uint16_t l = 0; l < L; ++l) {
        for (uint16_t e = 0; e < E; ++e) {
            order.push_back({ l, e });
        }
    }
    hot = { { 2, 1 }, { 0, 3 }, { 1, 0 }, { 0, 0 }, { 2, 2 } };

    common_expert_profile p;
    std::string err;

    // valid, with the table: a layer-order ranking of everything
    CHECK(load(write_profile("order", "STRP", 1, L, E, L*E, order, true), p, err), "layer order: %s", err.c_str());
    CHECK(p.has_table && p.ranked.size() == L*E && p.is_layer_order(), "layer order not detected");
    CHECK(p.rank_of(1, 2) == 6 && p.rank_of(2, 3) == 11, "ranks of the layer order");
    CHECK(common_expert_profile_check(p, L, E, err), "check: %s", err.c_str());
    CHECK(!common_expert_profile_check(p, L + 1, E, err), "a shape mismatch passed");

    // valid, a real ranking of some pairs, with and without the table
    CHECK(load(write_profile("hot", "STRP", 1, L, E, 8, hot, true), p, err), "hot: %s", err.c_str());
    CHECK(p.has_table && !p.is_layer_order() && p.ranked.size() == hot.size(), "hot ranking");
    CHECK(p.rank_of(2, 1) == 0 && p.rank_of(0, 3) == 1 && p.rank_of(1, 1) == -1 && p.slots == 8, "hot ranks");
    CHECK(load(write_profile("notable", "STRP", 1, L, E, 8, hot, false), p, err), "no table: %s", err.c_str());
    CHECK(!p.has_table && p.rank_of(2, 2) == 4, "no table ranks");

    // refusals
    CHECK(!load(write_profile("magic", "STRQ", 1, L, E, 8, hot, true), p, err), "a wrong magic passed");
    CHECK(!load(write_profile("version", "STRP", 2, L, E, 8, hot, true), p, err), "version 2 passed");
    CHECK(!load(write_profile("slots", "STRP", 1, L, E, 4, hot, true), p, err), "more ranked pairs than slots passed");
    CHECK(!load(write_profile("range", "STRP", 1, L, E, 8, { { 0, 0 }, { 3, 0 } }, false), p, err), "a layer out of range passed");
    CHECK(!load(write_profile("twice", "STRP", 1, L, E, 8, { { 0, 1 }, { 0, 1 } }, false), p, err), "a pair ranked twice passed");
    CHECK(!load(write_profile("cutrank", "STRP", 1, L, E, 8, hot, false, false, 2), p, err), "a truncated ranking passed");
    CHECK(!load(write_profile("badtable", "STRP", 1, L, E, 8, hot, true, true), p, err), "a disagreeing table passed");
    CHECK(!load(write_profile("cuttable", "STRP", 1, L, E, 8, hot, true, false, 4), p, err), "a truncated table passed");
    CHECK(!load(write_profile("trailing", "STRP", 1, L, E, 8, hot, true, false, 0, true), p, err), "trailing data passed");
    CHECK(!common_expert_profile_load(tmp_path("missing"), p, err), "a missing file passed");
    // a header that asks for more than the file holds, or for a huge table, is refused before anything is allocated
    CHECK(!load(write_profile("huge", "STRP", 1, 60000, 60000, 8, hot, false), p, err), "a huge shape passed");
    CHECK(!load(write_profile("short", "STRP", 1, L, E, 4000, std::vector<pair_le>(5, { 0, 0 }), false, false, 8), p, err),
          "a file shorter than its header says passed");

    if (g_fail) {
        fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}

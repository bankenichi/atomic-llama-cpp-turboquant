// The routed-expert prompt walk on Basalt's MMQ (ggml-cuda/basalt-mmq-prompt.h, GGML_CUDA_BASALT_ON=mmqprompt) on the
// CPU: the dispatch decision (each refusal and its reason), the product plan for the three weight layouts (a .basalt
// pack's blobs, a merged gate_up tensor, a GGUF model's three tensors), and the per-expert scales the SwiGLU reads from
// the products' scale tensors. The expected byte counts are worked out by hand from the block sizes (NVFP4: 64 values in
// 36 bytes; MXFP4: 32 values in 17 bytes). Fork addition, Basalt port round K, design c.
// Written by an AI agent (Claude Opus 5.5).

#include "basalt-mmq-prompt.h"

#include <cstdio>

static int g_failures = 0;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); g_failures++; } } while (0)

// a request the walk takes: the 35B-A3B experts' prompt chunk as a .basalt pack asks for it
static basalt_mmqp_req base_req() {
    basalt_mmqp_req r;
    r.opt_in    = true;
    r.tokens    = 4096;
    r.n_expert  = 256;
    r.swiglu    = true;
    r.act_q8    = true;
    r.type_g    = GGML_TYPE_NVFP4;
    r.type_u    = GGML_TYPE_NVFP4;
    r.type_d    = GGML_TYPE_NVFP4;
    r.fits      = true;
    r.read_past = 0;
    r.scales_ok = true;
    r.piece     = 4096;
    return r;
}

static void test_choose() {
    CHECK(basalt_mmqp_choose(base_req()) == BASALT_MMQP_OK);

    basalt_mmqp_req r = base_req();
    r.opt_in = false;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_OFF);

    // 16 tokens are the grouped decode kernel's; 17 the walk's
    r = base_req();
    r.tokens = 16;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_TOKENS);
    r.tokens = 17;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_OK);

    // moe_sort takes 512 experts
    r = base_req();
    r.n_expert = 512;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_OK);
    r.n_expert = 513;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_EXPERTS);
    r.n_expert = 0;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_EXPERTS);

    r = base_req();
    r.swiglu = false;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_GLU);

    // 4-bit activations (a GGUF NVFP4 model on Blackwell by default) stay with ggml-cuda or the FP4 prompt kernels
    r = base_req();
    r.act_q8 = false;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_ACT);

    // MXFP4 too; another type, or gate and up of two types, no
    r = base_req();
    r.type_g = r.type_u = r.type_d = GGML_TYPE_MXFP4;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_OK);
    r.type_d = GGML_TYPE_NVFP4;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_OK);
    r = base_req();
    r.type_d = GGML_TYPE_Q8_0;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_TYPES);
    r = base_req();
    r.type_u = GGML_TYPE_MXFP4;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_TYPES);
    r = base_req();
    r.type_g = r.type_u = GGML_TYPE_Q4_K;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_TYPES);

    r = base_req();
    r.fits = false;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_FITS);
    r = base_req();
    r.read_past = 36;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_READ_PAST);
    r = base_req();
    r.scales_ok = false;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_SCALES);
    // no piece fits under the pool cap (review of round K, S1)
    r = base_req();
    r.piece = 0;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_POOL);
    r.piece = 17;
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_OK);

    // the reasons are checked in this order: an off switch wins over everything
    r = basalt_mmqp_req();
    CHECK(basalt_mmqp_choose(r) == BASALT_MMQP_OFF);

    for (int w = BASALT_MMQP_OK; w <= BASALT_MMQP_POOL; ++w) {
        CHECK(basalt_mmqp_why_name((basalt_mmqp_why) w)[0] != '?');
    }
}

static void test_scales() {
    // none; one an expert; one for all; anything else, or an activation scale, no
    CHECK( basalt_mmqp_scale_ok(false, false, false, 0, 256, false));
    CHECK( basalt_mmqp_scale_ok(true, true, true, 256, 256, false));
    CHECK( basalt_mmqp_scale_ok(true, true, true, 1, 256, false));
    CHECK(!basalt_mmqp_scale_ok(true, true, true, 128, 256, false));
    CHECK(!basalt_mmqp_scale_ok(true, false, true, 256, 256, false));
    CHECK(!basalt_mmqp_scale_ok(true, true, false, 256, 256, false));
    CHECK(!basalt_mmqp_scale_ok(false, false, false, 0, 256, true));

    // the SwiGLU's {s_gate, s_up, s_down, 0}: gate one an expert, up none (1), down one for all
    const float sg[3] = { 0.5f, 0.75f, 2.0f };
    const float sd[1] = { 4.0f };
    basalt_mmqp_tail t = basalt_mmqp_tail_of(2, sg, 3, nullptr, 0, sd, 1);
    CHECK(t.g == 2.0f && t.u == 1.0f && t.d == 4.0f && t.z == 0.0f);
    t = basalt_mmqp_tail_of(0, sg, 3, nullptr, 0, sd, 1);
    CHECK(t.g == 0.5f && t.u == 1.0f && t.d == 4.0f);
    // a merged gate_up: the one scale for both halves
    t = basalt_mmqp_tail_of(1, sg, 3, sg, 3, nullptr, 0);
    CHECK(t.g == 0.75f && t.u == 0.75f && t.d == 1.0f);
    // a tensor pointer with no values counts as none
    t = basalt_mmqp_tail_of(1, sg, 0, nullptr, 0, nullptr, 0);
    CHECK(t.g == 1.0f);
}

static bool same(const basalt_mmqp_product & p, ggml_type type, int64_t w_off, int64_t rows, int64_t cols, int64_t eb,
                 int64_t dst_col, int64_t ld, bool from_h) {
    return p.type == type && p.w_off == w_off && p.w_rows == rows && p.w_cols == cols && p.expert_bytes == eb &&
        p.dst_col == dst_col && p.ld_dst == ld && p.from_h == from_h;
}

static void test_plan() {
    // sizes: NVFP4 row of 2048 = 32 blocks x 36 = 1152 bytes, gate [512 rows] = 589,824; down row of 512 = 8 x 36 = 288,
    // down [2048 rows] = 589,824. ggml_row_size agrees:
    CHECK(ggml_row_size(GGML_TYPE_NVFP4, 2048) == 1152);
    CHECK(ggml_row_size(GGML_TYPE_NVFP4, 512) == 288);

    // a .basalt pack's blob: gate rows, up rows (at 589,824), down rows (at 1,179,648), the 16-byte tail; the MoE
    // cache's stride rounds 1,769,488 up to whole 144 bytes (lcm of 16 and 36): 1,769,616
    basalt_mmqp_layout L;
    L.type_g = L.type_u = L.type_d = GGML_TYPE_NVFP4;
    L.n_embd   = 2048;
    L.n_ff     = 512;
    L.up_off   = 589824;
    L.down_off = 1179648;
    L.g_stride = L.u_stride = L.d_stride = 1769616;
    basalt_mmqp_product p[3];
    int n = basalt_mmqp_plan(L, p);
    CHECK(n == 2);
    CHECK(same(p[0], GGML_TYPE_NVFP4, 0, 1024, 2048, 1769616, 0, 1024, false));
    CHECK(same(p[1], GGML_TYPE_NVFP4, 1179648, 2048, 512, 1769616, 0, 2048, true));

    // a merged gate_up tensor (one [2 n_ff] product), down in a tensor of its own 7,000,000 bytes after it
    L = basalt_mmqp_layout();
    L.type_g = L.type_u = GGML_TYPE_MXFP4;
    L.type_d = GGML_TYPE_MXFP4;
    L.n_embd   = 2048;
    L.n_ff     = 512;
    L.merged   = true;
    L.up_off   = 512*(int64_t) ggml_row_size(GGML_TYPE_MXFP4, 2048);   // 512 x 64 blocks x 17 = 557,056
    CHECK(L.up_off == 557056);
    L.down_off = 7000000;
    L.g_stride = L.u_stride = 2*557056;
    L.d_stride = 2048*(int64_t) ggml_row_size(GGML_TYPE_MXFP4, 512);   // 2048 x 16 x 17 = 557,056
    n = basalt_mmqp_plan(L, p);
    CHECK(n == 2);
    CHECK(same(p[0], GGML_TYPE_MXFP4, 0, 1024, 2048, 1114112, 0, 1024, false));
    CHECK(same(p[1], GGML_TYPE_MXFP4, 7000000, 2048, 512, 557056, 0, 2048, true));

    // a GGUF model: three tensors, each expert's matrix right after the previous one's (strides of one matrix); up
    // 300,000,000 bytes after gate, down before it (a negative offset). Gate and up are two products into the two halves
    L = basalt_mmqp_layout();
    L.type_g = L.type_u = L.type_d = GGML_TYPE_NVFP4;
    L.n_embd   = 2048;
    L.n_ff     = 512;
    L.up_off   = 300000000;
    L.down_off = -150994944;
    L.g_stride = L.u_stride = L.d_stride = 589824;
    n = basalt_mmqp_plan(L, p);
    CHECK(n == 3);
    CHECK(same(p[0], GGML_TYPE_NVFP4, 0, 512, 2048, 589824, 0, 1024, false));
    CHECK(same(p[1], GGML_TYPE_NVFP4, 300000000, 512, 2048, 589824, 512, 1024, false));
    CHECK(same(p[2], GGML_TYPE_NVFP4, -150994944, 2048, 512, 589824, 0, 2048, true));

    // the up tensor starting right after the gate's first expert, both one matrix an expert: still two products (the
    // gate tensor's second expert is there, not the first expert's up rows)
    L.up_off = 589824;
    n = basalt_mmqp_plan(L, p);
    CHECK(n == 3);
    // gate and up rows of each expert together, 1,179,648 bytes an expert: one product; with the up rows on another
    // stride, two
    L.g_stride = L.u_stride = 1179648;
    n = basalt_mmqp_plan(L, p);
    CHECK(n == 2);
    CHECK(same(p[0], GGML_TYPE_NVFP4, 0, 1024, 2048, 1179648, 0, 1024, false));
    L.u_stride = 589824;
    n = basalt_mmqp_plan(L, p);
    CHECK(n == 3);
}

// Review of round K, S2: Basalt's mmq::fits is asked for the rows each planned product runs. MMQ picks its "fallback"
// tile configurations when a product's rows are not a multiple of 128, so the [2 n_ff] gate/up product of adjacent
// rows can need another configuration than an n_ff check finds. The card below has a tile only for the fallback
// configurations (rows not a multiple of 128): with n_ff = 192 (a multiple of 64, not of 128) and adjacent gate and up
// rows, the first version's check (n_ff rows for gate and up) said yes while the product that runs has 384 rows.
static void test_plan_fits() {
    basalt_mmqp_layout L;
    L.type_g = L.type_u = L.type_d = GGML_TYPE_NVFP4;
    L.n_embd = 2112;  // 33 NVFP4 blocks: 2112 rows of down, not a multiple of 128
    L.n_ff   = 192;
    const int64_t gate_bytes = L.n_ff*(int64_t) ggml_row_size(GGML_TYPE_NVFP4, L.n_embd);  // 192 x 33 x 36 = 228,096
    CHECK(gate_bytes == 228096);
    L.up_off   = gate_bytes;
    L.down_off = 2*gate_bytes;
    L.g_stride = L.u_stride = L.d_stride = 3*gate_bytes;  // one blob an expert: gate, up, down rows

    int64_t asked[4] = {};
    int     n_asked  = 0;
    auto record = [&](int, int64_t rows) { if (n_asked < 4) { asked[n_asked] = rows; } n_asked++; return true; };
    CHECK(basalt_mmqp_plan_fits(L, record));
    CHECK(n_asked == 2 && asked[0] == 384 && asked[1] == 2112);

    auto fallback_only = [](int, int64_t rows) { return rows % 128 != 0; };
    const bool first_version = fallback_only(0, L.merged ? 2*L.n_ff : L.n_ff) && fallback_only(0, L.n_ff) &&
                               fallback_only(0, L.n_embd);
    CHECK(first_version);                                // the check before the fix: yes
    CHECK(!basalt_mmqp_plan_fits(L, fallback_only));     // the 384-row product has no tile: the walk is refused

    // gate and up apart (two products of 192 rows): the fallback tiles serve them
    L.u_stride = 2*gate_bytes;
    n_asked = 0;
    CHECK(basalt_mmqp_plan_fits(L, record));
    CHECK(n_asked == 3 && asked[0] == 192 && asked[1] == 192 && asked[2] == 2112);
    CHECK(basalt_mmqp_plan_fits(L, fallback_only));

    // a merged gate_up: one [2 n_ff] product
    L.merged = true;
    n_asked = 0;
    CHECK(basalt_mmqp_plan_fits(L, record));
    CHECK(n_asked == 2 && asked[0] == 384);
}

// Basalt's mmq::q8_bytes: rows of pad512(cols) values, 144 bytes (block_q8_1_mmq) per 128, plus 128 blocks
static size_t q8_bytes(int64_t rows, int64_t cols) {
    const int64_t pad = (cols + 511)/512*512;
    return (size_t) rows*(size_t) pad*144/128 + 128*144;
}

// moe_sort's scratch: one count per expert per block of 1,024 pairs (kSortPairs)
static size_t sort_bytes(int64_t pairs, int64_t n_expert) {
    return (size_t) ((pairs + 1023)/1024)*(size_t) n_expert*sizeof(int32_t);
}

// Review of round K, S1: the walk's pool bytes, and the pieces it runs in under the cap
static void test_pieces() {
    const int64_t K = 8, N = 2048, FF = 512, E = 256;
    auto bytes = [&](int64_t t) {
        const int64_t P = K*t;
        return basalt_mmqp_pool_bytes(P, FF, E, q8_bytes(P, N), q8_bytes(P, FF), sort_bytes(P, E));
    };
    // 4,096 tokens of the 35B-A3B's experts, by hand: P = 32,768 rows; router rows 131,072; sort 32 x 256 x 4 = 32,768;
    // bounds 1,028; tokens, ggml rows, experts 393,216; q8_1 activations 32,768 x 2,304 + 18,432 = 75,515,904;
    // identity 131,072; GU 134,217,728; q8_1 H 32,768 x 576 + 18,432 = 18,892,800; tails 4,096; H 67,108,864
    CHECK(bytes(4096) == 296428548u);
    const size_t cap = k_basalt_mmqp_pool_cap_default;
    CHECK(cap == 536870912u);
    CHECK(bytes(4096) <= cap && bytes(8192) > cap);

    CHECK(basalt_mmqp_piece_tokens(4096, cap, bytes) == 4096);    // one piece
    CHECK(basalt_mmqp_piece_tokens(16384, cap, bytes) == 4096);   // 16,384 > 8,192 > cap: four pieces of 4,096
    CHECK(basalt_mmqp_piece_tokens(9000, cap, bytes) == 4500);    // two pieces
    CHECK(basalt_mmqp_piece_tokens(9001, cap, bytes) == 4501);    // halves round up: two pieces, the last one shorter
    CHECK(basalt_mmqp_piece_tokens(16384, 0, bytes) == 16384);    // no cap
    CHECK(basalt_mmqp_piece_tokens(100, cap, bytes) == 100);
    // a cap below even a 17-token piece: none (the chunk stays on ggml-cuda's MMQ)
    CHECK(bytes(17) > ((size_t) 1 << 20));
    CHECK(basalt_mmqp_piece_tokens(4096, (size_t) 1 << 20, bytes) == 0);
    // the halving stops at 17 tokens: a cap between bytes(17) and bytes(18)
    CHECK(basalt_mmqp_piece_tokens(40, bytes(17), bytes) == 17);
}

int main() {
    test_choose();
    test_scales();
    test_plan();
    test_plan_fits();
    test_pieces();
    if (g_failures) {
        std::fprintf(stderr, "test-basalt-mmq-prompt: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-basalt-mmq-prompt: all checks passed\n");
    return 0;
}

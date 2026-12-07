// The CUDA GDN conv chain fusion against the same backend's unfused ops, byte for byte.
//
//   test-gdn-conv-fusion
//
// The fused kernel (ggml-cuda/ssm-conv.cu, ssm_conv_gdn_fused_f32) does per element the arithmetic of the ops it
// replaces (the conv-state reads and write-backs, the SSM_CONV sum in tap order with its 0.0f bias, SILU, the L2 norm of
// the q/k rows), so its outputs must be bit-identical to the unfused CUDA ops', not merely close to the CPU's (which
// test-backend-ops checks under a tolerance). For each case the delta-net decode chain is built as the model builds it
// (the conv state gathered from the cache by ids, or read in place as a view of its cache row; 1-16 new tokens; 0-7
// rollback snapshot rows written back), run on CUDA with the fusion forced on and then forced off
// (ggml_backend_cuda_gdn_conv_fusion_override), from the same inputs, and the L2_NORM output, the SILU output and the
// whole conv-state cache are compared bit for bit. The fusion counters (ggml_backend_cuda_gdn_conv_stats) must show
// the first run fused, of the expected kind, and the second unfused, so the comparison is between the two paths.
// CUDA graphs are switched off (GGML_CUDA_DISABLE_GRAPHS) so that each run evaluates its graph.
// Without a CUDA backend (a CPU build) the test reports that it was skipped and passes.
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct conv_case {
    int64_t d_conv, head_dim, n_qk_rows, n_ch;
    int     src_row, dst_row;
    int64_t n_t, n_rs;
    bool    in_place;
};

struct run_out {
    std::vector<uint8_t> l2, y, cache;
    int64_t gathered = 0, in_place = 0, unfused = 0;
};

using stats_fn    = void (*)(int64_t *, int64_t *, int64_t *);
using reset_fn    = void (*)();
using override_fn = void (*)(int);

static run_out run_case(ggml_backend_t backend, const conv_case & c, bool fused, stats_fn stats, reset_fn reset,
                        override_fn force) {
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    const int64_t mem_size = 3;
    const int64_t n_rows   = c.n_rs == 0 ? 3 : mem_size * (1 + c.n_rs);
    const int64_t row_n    = (c.d_conv - 1) * c.n_ch;
    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row_n, n_rows);
    ggml_tensor * ids   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.n_ch, c.n_t);
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.d_conv, c.n_ch);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * state = c.in_place ? ggml_view_2d(ctx, cache, row_n, 1, cache->nb[1], c.src_row * cache->nb[1])
                                     : ggml_get_rows(ctx, cache, ids);
    state = ggml_reshape_3d(ctx, state, c.d_conv - 1, c.n_ch, 1);
    ggml_tensor * xs = ggml_scale(ctx, x, 1.0f); // a computed tensor, as the projection is in the model
    ggml_tensor * xt = ggml_transpose(ctx, ggml_reshape_3d(ctx, xs, c.n_ch, c.n_t, 1));
    ggml_tensor * conv_input = ggml_concat(ctx, state, xt, 0);
    const int64_t K = c.n_rs + 1;
    for (int64_t t = c.n_rs == 0 ? K : 1; t <= K; ++t) {
        const int64_t s_idx = c.n_rs == 0 ? c.n_t : std::max<int64_t>(0, c.n_t - K + t);
        const int64_t row   = c.n_rs == 0 ? c.dst_row : (K - t) * mem_size + c.dst_row;
        ggml_tensor * last = ggml_view_3d(ctx, conv_input, c.d_conv - 1, c.n_ch, 1, conv_input->nb[1], conv_input->nb[2],
                                          ggml_row_size(conv_input->type, s_idx));
        ggml_tensor * upd  = ggml_view_2d(ctx, cache, row_n, 1, cache->nb[1], row * cache->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, last, upd));
    }
    ggml_tensor * y   = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_input, w));
    ggml_tensor * qk  = ggml_view_4d(ctx, y, c.head_dim, c.n_qk_rows, c.n_t, 1, ggml_row_size(y->type, c.head_dim), y->nb[1],
                                     y->nb[1] * c.n_t, 0);
    ggml_tensor * out = ggml_l2_norm(ctx, qk, 1e-6f);
    // no output flags: the matcher leaves a chain whose SILU or L2_NORM is a graph output unfused (its result would be
    // written early); every tensor of this context has its own memory (ggml_backend_alloc_ctx_tensors), so both are
    // read back after the run all the same
    ggml_build_forward_expand(gf, y);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        throw std::runtime_error("cannot allocate the case's tensors");
    }

    // the same inputs in both runs (fixed seed per case)
    std::mt19937 rng(1234 + (uint32_t) (c.n_t * 31 + c.n_rs * 7 + c.in_place));
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (ggml_tensor * t : { cache, x, w }) {
        std::vector<float> v(ggml_nelements(t));
        for (auto & e : v) { e = u(rng); }
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }
    const int32_t row = c.src_row;
    ggml_backend_tensor_set(ids, &row, 0, sizeof(row));

    force(fused ? 1 : 0);
    reset();
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("graph compute failed");
    }
    ggml_backend_synchronize(backend);
    run_out r;
    stats(&r.gathered, &r.in_place, &r.unfused);
    force(-1);
    for (auto [t, dst] : { std::pair<ggml_tensor *, std::vector<uint8_t> *>{ out, &r.l2 }, { y, &r.y }, { cache, &r.cache } }) {
        dst->resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, dst->data(), 0, ggml_nbytes(t));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}

int main() {
#ifdef _WIN32
    _putenv_s("GGML_CUDA_DISABLE_GRAPHS", "1");
#else
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
#endif
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
        printf("no CUDA device: skipped\n");
        return 0;
    }
    auto stats = (stats_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_gdn_conv_stats");
    auto reset = (reset_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_gdn_conv_reset");
    auto force = (override_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_gdn_conv_fusion_override");
    if (!stats || !reset || !force) {
        fprintf(stderr, "FAIL: this CUDA build has no GDN conv fusion counters\n");
        return 1;
    }
    ggml_backend_t backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    if (backend == nullptr) {
        fprintf(stderr, "FAIL: cannot initialise the CUDA backend\n");
        return 1;
    }

    std::vector<conv_case> cases;
    // gathered state (a drafter's verify step): decode widths, with and without rollback snapshot rows
    for (int64_t n_t : { 1, 2, 4, 9, 16 }) {
        cases.push_back({ 4, 128, 32, 4096 + 1024, 1, 1, n_t, 0, false });
        cases.push_back({ 4, 128, 32, 4096 + 1024, 4, 1, n_t, 7, false });
    }
    cases.push_back({ 4, 256, 8, 4096 + 2048, 2, 0, 4, 3, false });
    cases.push_back({ 3, 64, 4, 512, 1, 1, 3, 2, false });
    cases.push_back({ 5, 32, 6, 256, 0, 1, 7, 7, false });
    // in place (build_rs from the cache: a decode step without a drafter), the row read written back or another row
    for (int64_t n_t : { 1, 4, 16 }) {
        cases.push_back({ 4, 128, 32, 4096 + 1024, 1, 1, n_t, 0, true });
    }
    cases.push_back({ 4, 128, 32, 4096 + 1024, 0, 2, 1, 0, true });
    cases.push_back({ 4, 256, 8, 4096 + 2048, 2, 0, 1, 0, true });
    cases.push_back({ 5, 32, 6, 256, 0, 0, 1, 0, true });

    int n_fail = 0;
    for (const auto & c : cases) {
        char name[160];
        snprintf(name, sizeof(name), "d_conv=%" PRId64 ",head_dim=%" PRId64 ",n_ch=%" PRId64 ",src=%d,dst=%d,n_t=%" PRId64
                 ",n_rs=%" PRId64 ",%s", c.d_conv, c.head_dim, c.n_ch, c.src_row, c.dst_row, c.n_t, c.n_rs,
                 c.in_place ? "in place" : "gathered");
        try {
            const run_out f = run_case(backend, c, true,  stats, reset, force);
            const run_out p = run_case(backend, c, false, stats, reset, force);
            const bool fused_ok   = (c.in_place ? f.in_place : f.gathered) >= 1 && (c.in_place ? f.gathered : f.in_place) == 0 &&
                                    f.unfused == 0;
            const bool unfused_ok = p.gathered == 0 && p.in_place == 0 && p.unfused >= 1;
            const bool same = f.l2 == p.l2 && f.y == p.y && f.cache == p.cache;
            const bool ok = fused_ok && unfused_ok && same;
            printf("%s %s: fused run (gathered %" PRId64 ", in place %" PRId64 ", unfused %" PRId64 "), unfused run (unfused "
                   "%" PRId64 "), outputs %s\n", ok ? "ok  " : "FAIL", name, f.gathered, f.in_place, f.unfused, p.unfused,
                   same ? "bit-identical" : (f.l2 != p.l2 ? "L2 differs" : f.y != p.y ? "SILU differs" : "cache differs"));
            n_fail += !ok;
        } catch (const std::exception & e) {
            printf("FAIL %s: %s\n", name, e.what());
            ++n_fail;
        }
    }
    ggml_backend_free(backend);
    if (n_fail) {
        fprintf(stderr, "%d of %zu cases failed\n", n_fail, cases.size());
        return 1;
    }
    printf("all %zu cases passed\n", cases.size());
    return 0;
}

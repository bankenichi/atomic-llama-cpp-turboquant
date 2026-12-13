// The int8-row projection of a Basalt pack (dense_i8, head_i8 loaded as GGML_TYPE_I8 with an F32 row scale; ggml-cuda
// runs it on Basalt's dense_sk with the scale folded in) against the Q8_0 form of the same rows (block scale 1.0, the
// row scale applied after the product) on the same GPU backend, and both against a double-precision reference over the
// q8_1 activations both forms quantize to, with their scale as half (as mmvq and dense_sk keep it) and as float (as
// MMQ does), and against a third over Basalt's int8 rows (one scale a token, amax / 127: the I8 form's activations on
// Basalt's int8 prompt GEMM, which ggml-cuda takes from 17 columns for rows a multiple of 128 with
// GGML_CUDA_BASALT_ON=i8prompt). The shapes are
// Swift-Qwen4-35B-A3B's int8 projections; 1 to 8 columns take dense_sk's dp4a tiles, wider windows its tensor-core
// form or the prompt GEMM. Prints each form's relative RMS error against the references and the largest relative
// difference between the forms. Exits 0 (skipped) without a GPU that takes the op.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct shape {
    int K, N, cols;
};

// K, rows, columns: the 8192-row qkv, the 512-row shared-expert gate/up, the 2048-row outputs (K 4096), 4096-row gate,
// and the 248,320-row head; 1 to 9 columns (decode windows) and 16 to 512 (prompt ubatches)
const shape kShapes[] = {
    {2048, 8192, 1}, {2048, 8192, 4}, {2048, 8192, 17}, {2048, 8192, 128},
    {2048, 512, 4},  {2048, 512, 512},
    {4096, 2048, 4}, {4096, 2048, 512},
    {2048, 4096, 4}, {2048, 4096, 9},
    {2048, 248320, 4}, {2048, 248320, 16},
};

// ggml-cuda's q8_1 (quantize.cu): d = amax / 127 in float, q = round(x / d). mmvq and dense_sk store d as half
// (block_q8_1); MMQ, which ggml-cuda takes for Q8_0 above 8 columns, keeps it as float (block_q8_1_mmq, layout D4).
// d16 and d32 hold the two.
void q8_1_ref(const float * x, int K, std::vector<int8_t> & q, std::vector<double> & d16, std::vector<double> & d32) {
    q.resize(K);
    d16.resize(K / 32);
    d32.resize(K / 32);
    for (int b = 0; b < K / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(x[b*32 + i]));
        }
        const float db = amax / 127.0f;
        for (int i = 0; i < 32; ++i) {
            q[b*32 + i] = amax == 0.0f ? 0 : (int8_t) std::roundf(x[b*32 + i] / db);
        }
        d16[b] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(db));
        d32[b] = db;
    }
}

// Basalt's int8 rows (basalt/prefill/i8_rows.cuh): s = amax / 127 over the token's K values, q = rint(x * (127 / amax))
// clamped to +-127; the product scales the exact int32 sum once
void i8_row_ref(const float * x, int K, std::vector<int8_t> & q, double & s) {
    q.resize(K);
    float amax = 0.0f;
    for (int i = 0; i < K; ++i) {
        amax = std::max(amax, std::fabs(x[i]));
    }
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    for (int i = 0; i < K; ++i) {
        q[i] = (int8_t) std::max(-127.0f, std::min(127.0f, std::nearbyint(x[i] * inv)));
    }
    s = amax / 127.0f;
}

// each form's relative RMS error against the reference with the q8_1 activation scale as half [0], as float [1], and
// against Basalt's int8 rows [2]
struct result {
    double err_i8[3] = {0, 0, 0}, err_q8[3] = {0, 0, 0}, max_rel_diff = 0;
};

bool run(ggml_backend_t backend, const shape & s, result & r, bool & supported) {
    std::mt19937 rng(1234 + s.K + s.N + s.cols);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> scale(0.001f, 0.02f);
    std::normal_distribution<float> act(0.0f, 1.0f);

    std::vector<int8_t> w((size_t) s.N * s.K);
    for (auto & v : w) v = (int8_t) code(rng);
    std::vector<float> sc(s.N);
    for (auto & v : sc) v = scale(rng);
    std::vector<float> x((size_t) s.K * s.cols);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = act(rng) * (i % 97 == 0 ? 30.0f : 1.0f);   // a few outliers per block, as hidden states have
    }
    // the Q8_0 form: block scale 1.0 (0x3c00), the same 32 codes
    const size_t nb = (size_t) s.N * s.K / 32;
    std::vector<uint8_t> wq(nb * 34);
    for (size_t b = 0; b < nb; ++b) {
        wq[b*34 + 0] = 0x00;
        wq[b*34 + 1] = 0x3c;
        std::memcpy(&wq[b*34 + 2], &w[b*32], 32);
    }

    ggml_init_params params = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_tensor * ti = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8,   s.K, s.N);
    ggml_tensor * tq = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, s.K, s.N);
    ggml_tensor * ts = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32,  s.N);
    ggml_tensor * tx = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32,  s.K, s.cols);
    ggml_tensor * yi = ggml_mul_mat_ext(ctx.get(), ti, tx, ts, nullptr);
    ggml_tensor * yq = ggml_mul_mat_ext(ctx.get(), tq, tx, ts, nullptr);
    supported = ggml_backend_supports_op(backend, yi) && ggml_backend_supports_op(backend, yq);
    if (!supported) {
        return true;
    }
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, yi);
    ggml_build_forward_expand(gf, yq);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        std::fprintf(stderr, "K %d N %d cols %d: no buffer\n", s.K, s.N, s.cols);
        return false;
    }
    ggml_backend_tensor_set(ti, w.data(), 0, ggml_nbytes(ti));
    ggml_backend_tensor_set(tq, wq.data(), 0, ggml_nbytes(tq));
    ggml_backend_tensor_set(ts, sc.data(), 0, ggml_nbytes(ts));
    ggml_backend_tensor_set(tx, x.data(), 0, ggml_nbytes(tx));
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "K %d N %d cols %d: compute failed\n", s.K, s.N, s.cols);
        return false;
    }
    std::vector<float> oi((size_t) s.N * s.cols), oq(oi.size());
    ggml_backend_tensor_get(yi, oi.data(), 0, ggml_nbytes(yi));
    ggml_backend_tensor_get(yq, oq.data(), 0, ggml_nbytes(yq));

    double se_i[3] = {0, 0, 0}, se_q[3] = {0, 0, 0}, ss = 0, ref_max = 0;
    std::vector<int8_t> q, qr;
    std::vector<double> d16, d32;
    std::vector<double> ref[3] = { std::vector<double>(s.N), std::vector<double>(s.N), std::vector<double>(s.N) };
    for (int c = 0; c < s.cols; ++c) {
        q8_1_ref(x.data() + (size_t) c * s.K, s.K, q, d16, d32);
        double sr = 0;
        i8_row_ref(x.data() + (size_t) c * s.K, s.K, qr, sr);
        for (int n = 0; n < s.N; ++n) {
            const int8_t * wr = w.data() + (size_t) n * s.K;
            double acc16 = 0, acc32 = 0;
            int64_t dot_row = 0;
            for (int b = 0; b < s.K / 32; ++b) {
                int64_t dot = 0;
                for (int i = 0; i < 32; ++i) {
                    dot     += (int64_t) wr[b*32 + i] * q[b*32 + i];
                    dot_row += (int64_t) wr[b*32 + i] * qr[b*32 + i];
                }
                acc16 += d16[b] * (double) dot;
                acc32 += d32[b] * (double) dot;
            }
            ref[0][n] = acc16 * sc[n];
            ref[1][n] = acc32 * sc[n];
            ref[2][n] = (double) dot_row * sr * sc[n];
            ref_max = std::max(ref_max, std::fabs(ref[0][n]));
        }
        for (int n = 0; n < s.N; ++n) {
            const double a = oi[(size_t) c * s.N + n], b = oq[(size_t) c * s.N + n];
            for (int k = 0; k < 3; ++k) {
                se_i[k] += (a - ref[k][n]) * (a - ref[k][n]);
                se_q[k] += (b - ref[k][n]) * (b - ref[k][n]);
            }
            ss += ref[0][n] * ref[0][n];
        }
    }
    for (int c = 0; c < s.cols; ++c) {
        for (int n = 0; n < s.N; ++n) {
            const double a = oi[(size_t) c * s.N + n], b = oq[(size_t) c * s.N + n];
            r.max_rel_diff = std::max(r.max_rel_diff, std::fabs(a - b) / ref_max);
        }
    }
    for (int k = 0; k < 3; ++k) {
        r.err_i8[k] = std::sqrt(se_i[k] / ss);
        r.err_q8[k] = std::sqrt(se_q[k] / ss);
    }
    return true;
}

} // namespace

int main() {
    ggml_backend_load_all();
    ggml_backend_t backend = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && backend == nullptr; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            backend = ggml_backend_dev_init(dev, nullptr);
        }
    }
    if (backend == nullptr) {
        std::printf("SKIP: no GPU backend\n");
        return 0;
    }
    std::printf("backend %s\n", ggml_backend_name(backend));
    // each form quantizes the activations to the codes of one reference (q8_1 for Q8_0, and for I8 on dense_sk; Basalt's
    // int8 rows for I8 on its prompt GEMM, GGML_CUDA_BASALT_ON=i8prompt from 17 columns) and takes exact int32 dots; only
    // the float sums' order and the precision of the activation scale (half or float, see q8_1_ref) differ, so each form
    // is within float rounding of one reference (the bound allows the rare code that a fast-math division rounds the
    // other way). The I8 form's line names the reference it matches; GGML_CUDA_BASALT_LOG=1 names the kernels
    const double kBound = 1e-5;
    const char * kRefName[3] = { "q8_1 half", "q8_1 float", "int8 rows" };
    int failed = 0, run_n = 0;
    for (const shape & s : kShapes) {
        result r;
        bool supported = false;
        if (!run(backend, s, r, supported)) {
            ++failed;
            continue;
        }
        if (!supported) {
            std::printf("K %5d  N %6d  cols %3d: not supported by the backend\n", s.K, s.N, s.cols);
            continue;
        }
        ++run_n;
        const int i8_ref = (int) (std::min_element(r.err_i8, r.err_i8 + 3) - r.err_i8);
        const bool ok = r.err_i8[i8_ref] <= kBound && std::min(r.err_q8[0], r.err_q8[1]) <= kBound;
        failed += ok ? 0 : 1;
        std::printf("K %5d  N %6d  cols %3d: rel RMS vs reference (q8_1 half / q8_1 float / int8 rows) I8 %.2e / %.2e / "
            "%.2e (%s), Q8_0 %.2e / %.2e / %.2e; max |I8 - Q8_0| / max|ref| %.2e  %s\n", s.K, s.N, s.cols, r.err_i8[0],
            r.err_i8[1], r.err_i8[2], kRefName[i8_ref], r.err_q8[0], r.err_q8[1], r.err_q8[2], r.max_rel_diff,
            ok ? "OK" : "FAIL");
    }
    ggml_backend_free(backend);
    if (run_n == 0) {
        std::printf("SKIP: the backend takes no I8 shape\n");
        return 0;
    }
    std::printf(failed == 0 ? "OK\n" : "FAILED: %d shape(s)\n", failed);
    return failed == 0 ? 0 : 1;
}

// The fused hyper-connection read (GGML_OP_HC_MIX, ggml_hc_mix) against the unfused ops it replaces in the Qwen4exp
// graph (the previous half's write as r + bo*2*sigmoid(inj/hc), the grouped RMSNorm with its gain, the 8-bit down and
// up products with their row scales, SiLU, the sigmoid gate, the stream mean and the BF16 inject product), all on the
// CPU backend, on small shapes and on Swift-Qwen4-35B-A3B's (n_embd 2048, 4 streams, rank 256). The op rounds where
// Basalt's hc_fp8_mix rounds (E4M3 activations, E4M3 rank vector), the unfused ops do not, so the mixed stream is held
// to Basalt's own bounds against its CPU reference (largest difference 3e-2 and RMS 1e-2 of the token's largest value),
// the written streams to 2e-6 of their largest value and the inject coefficients to 1e-4 of their magnitude.
//
// With a GPU backend that takes the op (ggml-cuda unless GGML_CUDA_BASALT_OFF=hcmix: Basalt's read of verify windows),
// the GPU result is compared with the CPU op's under Basalt's bounds (inject 1e-5), for windows of 1 to 520 tokens
// (two of the read's 512-token slices), with and without the write and the inject matrix, and every token of a
// 16-token window has to come out bit for bit as it does alone. Without such a backend that part is skipped.
//
// The prompt's form (ggml_hc_mix_bf16, round L row 3: the residual in BF16 between reads, Basalt's prompt-chunk
// kernels) on the CPU against the same unfused ops with the residual and the block output rounded to BF16 (mixed 3e-2
// and 1e-2 RMS, streams 4e-3, inject 4e-3), and a chain of two reads, the second in place on the first's result,
// against the two reads run apart, bit for bit. With GGML_CUDA_BASALT_ON=hcprompt the GPU's form is compared with the
// CPU's (inject 1e-4) for 1 to 2,051 tokens, and its in-place chain with the CPU's.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct problem {
    int64_t H, hc, LR, T;
    std::vector<float>       r, bo, inj, wn, sd, su;
    std::vector<uint8_t>     wd, wu;
    std::vector<ggml_bf16_t> wi;
};

problem make_problem(int64_t H, int64_t hc, int64_t LR, int64_t T, uint32_t seed) {
    problem p;
    p.H = H; p.hc = hc; p.LR = LR; p.T = T;
    const int64_t D = hc*H;

    std::mt19937 rng(seed);
    std::normal_distribution<float>       nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);

    auto fill = [&](std::vector<float> & v, int64_t n, float s) {
        v.resize(n);
        for (auto & x : v) {
            x = s*nd(rng);
        }
    };
    fill(p.r,   T*D, 1.0f);
    fill(p.bo,  T*H, 1.0f);
    fill(p.inj, T*hc, 2.0f);
    p.wn.resize(D);
    for (auto & x : p.wn) {
        x = 1.0f + 0.1f*nd(rng);
    }
    // the 8-bit rows: E4M3 codes of values within the format's range, and their F32 row scales
    const auto * tt = ggml_get_type_traits(GGML_TYPE_F8_E4M3);
    std::vector<float> tmp;
    fill(tmp, LR*D, 64.0f);
    p.wd.resize(LR*D);
    tt->from_float_ref(tmp.data(), p.wd.data(), LR*D);
    fill(tmp, D*LR, 64.0f);
    p.wu.resize(D*LR);
    tt->from_float_ref(tmp.data(), p.wu.data(), D*LR);
    // BF16 values, as a pack's scales are (the CUDA form reads them in BF16)
    auto bf16 = [](float x) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x)); };
    p.sd.resize(LR);
    for (auto & x : p.sd) {
        x = bf16(ud(rng) / (64.0f*std::sqrt((float) D)));
    }
    p.su.resize(D);
    for (auto & x : p.su) {
        x = bf16(4.0f*ud(rng) / (64.0f*std::sqrt((float) LR)));
    }
    p.wi.resize(hc*D);
    for (auto & x : p.wi) {
        x = ggml_fp32_to_bf16(nd(rng) / std::sqrt((float) D));
    }
    return p;
}

// the tensors of one window [t0, t0 + T) of the problem, in a context allocated on `be`
struct window {
    ggml_context *          ctx = nullptr;
    ggml_backend_buffer_t   buf = nullptr;
    ggml_tensor * r = nullptr, * bo = nullptr, * inj = nullptr, * wn = nullptr, * wd = nullptr, * sd = nullptr;
    ggml_tensor * wu = nullptr, * su = nullptr, * wi = nullptr;

    window(const problem & p, int64_t T, bool write, bool inject) {
        ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead_custom(256, false), nullptr, true };
        ctx = ggml_init(ip);
        const int64_t D = p.hc*p.H;
        r  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, p.H, p.hc, T);
        if (write) {
            bo  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.H, T);
            inj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.hc, T);
        }
        wn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.H, p.hc);
        wd = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, D, p.LR);
        sd = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, p.LR);
        wu = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, p.LR, D);
        su = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        if (inject) {
            wi = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, D, p.hc);
        }
    }

    void upload(ggml_backend_t be, const problem & p, int64_t t0) {
        buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        const int64_t D = p.hc*p.H;
        ggml_backend_tensor_set(r, p.r.data() + t0*D, 0, ggml_nbytes(r));
        if (bo) {
            ggml_backend_tensor_set(bo,  p.bo.data()  + t0*p.H,  0, ggml_nbytes(bo));
            ggml_backend_tensor_set(inj, p.inj.data() + t0*p.hc, 0, ggml_nbytes(inj));
        }
        ggml_backend_tensor_set(wn, p.wn.data(), 0, ggml_nbytes(wn));
        ggml_backend_tensor_set(wd, p.wd.data(), 0, ggml_nbytes(wd));
        ggml_backend_tensor_set(sd, p.sd.data(), 0, ggml_nbytes(sd));
        ggml_backend_tensor_set(wu, p.wu.data(), 0, ggml_nbytes(wu));
        ggml_backend_tensor_set(su, p.su.data(), 0, ggml_nbytes(su));
        if (wi) {
            ggml_backend_tensor_set(wi, p.wi.data(), 0, ggml_nbytes(wi));
        }
    }

    ~window() {
        if (buf) {
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
    }
};

// the op's three planes; empty when the backend does not take the op
std::vector<float> run_op(ggml_backend_t be, const problem & p, int64_t t0, int64_t T, bool write, bool inject) {
    window w(p, T, write, inject);
    ggml_tensor * out = ggml_hc_mix(w.ctx, w.r, w.bo, w.inj, w.wn, w.wd, w.sd, w.wu, w.su, w.wi, 1e-6f);
    ggml_cgraph * gf = ggml_new_graph_custom(w.ctx, 256, false);
    ggml_build_forward_expand(gf, out);
    // every tensor of the window's context, the result included, goes into one buffer of the backend
    w.upload(be, p, t0);
    if (!ggml_backend_supports_op(be, out)) {
        return {};
    }
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed\n");
        exit(1);
    }
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    return res;
}

// the unfused ops of the Qwen4exp graph (build_hc_combine, then build_hc_mix) on the same planes
std::vector<float> run_unfused(ggml_backend_t be, const problem & p, bool write, bool inject) {
    const int64_t H = p.H, hc = p.hc, T = p.T, D = hc*H;
    window w(p, T, write, inject);
    ggml_context * ctx = w.ctx;

    ggml_tensor * rp = w.r;
    if (write) {
        ggml_tensor * g = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, w.inj, 1.0f / (float) hc)), 2.0f);
        g = ggml_reshape_3d(ctx, g, 1, hc, T);
        ggml_tensor * b = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, w.bo, H, 1, T), H, hc, T, 1);
        rp = ggml_add(ctx, w.r, ggml_mul(ctx, b, g));
    }
    ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, rp, 1e-6f), w.wn);
    xn = ggml_reshape_2d(ctx, xn, D, T);
    ggml_tensor * lo = ggml_silu(ctx, ggml_scale(ctx, ggml_mul_mat_ext(ctx, w.wd, xn, w.sd, nullptr), 1.0f / (float) hc));
    ggml_tensor * gate = ggml_mul_mat_ext(ctx, w.wu, lo, w.su, nullptr);
    ggml_tensor * gated = ggml_reshape_3d(ctx, ggml_mul(ctx, xn, ggml_sigmoid(ctx, gate)), H, hc, T);
    ggml_tensor * mixed = ggml_cont(ctx, ggml_view_2d(ctx, gated, H, T, gated->nb[2], 0));
    for (int64_t c = 1; c < hc; ++c) {
        mixed = ggml_add(ctx, mixed, ggml_view_2d(ctx, gated, H, T, gated->nb[2], c*gated->nb[1]));
    }
    mixed = ggml_scale(ctx, mixed, 1.0f / (float) hc);
    ggml_tensor * inj_out = inject ? ggml_mul_mat(ctx, w.wi, xn) : nullptr;
    ggml_tensor * rp_out = ggml_cont(ctx, rp);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(gf, rp_out);
    ggml_build_forward_expand(gf, mixed);
    if (inj_out) {
        ggml_build_forward_expand(gf, inj_out);
    }
    // every tensor of the context, the intermediate ones included, goes into one buffer of the backend
    w.upload(be, p, 0);
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "unfused graph failed\n");
        exit(1);
    }
    std::vector<float> res(T*(D + H + hc), 0.0f);
    ggml_backend_tensor_get(rp_out, res.data(), 0, T*D*sizeof(float));
    ggml_backend_tensor_get(mixed, res.data() + T*D, 0, T*H*sizeof(float));
    if (inj_out) {
        ggml_backend_tensor_get(inj_out, res.data() + T*(D + H), 0, T*hc*sizeof(float));
    }
    return res;
}

struct bounds {
    double mixed_max, mixed_rms, r_max, inj_max;
};

struct worst {
    double mixed_max = 0, mixed_rms = 0, r_max = 0, inj_max = 0;
};

// a against the reference b, token by token; false (and a message) past the bounds
bool compare(const char * what, const problem & p, int64_t T, bool inject, const std::vector<float> & a,
        const std::vector<float> & b, const bounds & lim, worst & wst) {
    const int64_t H = p.H, hc = p.hc, D = hc*H;
    bool ok = true;
    for (int64_t t = 0; t < T; ++t) {
        // written streams
        double smax = 0, mx = 0;
        for (int64_t k = 0; k < D; ++k) {
            smax = std::max(smax, std::fabs((double) b[t*D + k]));
        }
        for (int64_t k = 0; k < D; ++k) {
            mx = std::max(mx, std::fabs((double) a[t*D + k] - b[t*D + k]));
        }
        wst.r_max = std::max(wst.r_max, mx / smax);
        if (mx / smax > lim.r_max) {
            fprintf(stderr, "%s: T %lld token %lld: written streams differ by %.3g of their largest value\n", what,
                    (long long) T, (long long) t, mx / smax);
            ok = false;
        }
        // mixed stream
        const float * am = a.data() + T*D + t*H;
        const float * bm = b.data() + T*D + t*H;
        smax = 0; mx = 0;
        double ss = 0;
        for (int64_t d = 0; d < H; ++d) {
            smax = std::max(smax, std::fabs((double) bm[d]));
        }
        for (int64_t d = 0; d < H; ++d) {
            const double e = std::fabs((double) am[d] - bm[d]);
            mx = std::max(mx, e);
            ss += e*e;
        }
        const double rms = std::sqrt(ss / H) / smax;
        wst.mixed_max = std::max(wst.mixed_max, mx / smax);
        wst.mixed_rms = std::max(wst.mixed_rms, rms);
        if (mx / smax > lim.mixed_max || rms > lim.mixed_rms) {
            fprintf(stderr, "%s: T %lld token %lld: mixed stream differs by %.3g (RMS %.3g) of its largest value\n", what,
                    (long long) T, (long long) t, mx / smax, rms);
            ok = false;
        }
        // inject coefficients, against their magnitude sum |xn*w| (xn from the reference's written streams)
        const float * ai = a.data() + T*(D + H) + t*hc;
        const float * bi = b.data() + T*(D + H) + t*hc;
        if (!inject) {
            for (int64_t j = 0; j < hc; ++j) {
                if (ai[j] != 0.0f) {
                    fprintf(stderr, "%s: T %lld token %lld: inject plane is not 0 without an inject matrix\n", what,
                            (long long) T, (long long) t);
                    ok = false;
                    break;
                }
            }
            continue;
        }
        std::vector<double> xn(D);
        for (int64_t c = 0; c < hc; ++c) {
            double s2 = 0;
            for (int64_t d = 0; d < H; ++d) {
                s2 += (double) b[t*D + c*H + d]*b[t*D + c*H + d];
            }
            const double inv = 1.0 / std::sqrt(s2 / H + 1e-6);
            for (int64_t d = 0; d < H; ++d) {
                xn[c*H + d] = b[t*D + c*H + d]*inv*p.wn[c*H + d];
            }
        }
        for (int64_t j = 0; j < hc; ++j) {
            double mag = 0;
            for (int64_t k = 0; k < D; ++k) {
                mag += std::fabs(xn[k]*ggml_bf16_to_fp32(p.wi[j*D + k]));
            }
            const double e = std::fabs((double) ai[j] - bi[j]) / mag;
            wst.inj_max = std::max(wst.inj_max, e);
            if (e > lim.inj_max) {
                fprintf(stderr, "%s: T %lld token %lld: inject %lld differs by %.3g of its magnitude\n", what,
                        (long long) T, (long long) t, (long long) j, e);
                ok = false;
            }
        }
    }
    return ok;
}

// the op's planes for tokens [t0, t0 + T) of a run over the whole problem
std::vector<float> slice(const problem & p, const std::vector<float> & all, int64_t t0, int64_t T) {
    const int64_t H = p.H, hc = p.hc, D = hc*H, N = p.T;
    std::vector<float> res;
    res.insert(res.end(), all.begin() + t0*D,             all.begin() + (t0 + T)*D);
    res.insert(res.end(), all.begin() + N*D + t0*H,       all.begin() + N*D + (t0 + T)*H);
    res.insert(res.end(), all.begin() + N*(D + H) + t0*hc, all.begin() + N*(D + H) + (t0 + T)*hc);
    return res;
}

// where two results of T tokens differ, plane by plane: elements that differ, the largest difference, the first one
void report_diff(const problem & p, int64_t T, const std::vector<float> & a, const std::vector<float> & b) {
    const int64_t H = p.H, hc = p.hc, D = hc*H;
    const struct { const char * name; int64_t off, n, per_token; } planes[] = {
        { "streams", 0, T*D, D }, { "mixed", T*D, T*H, H }, { "inject", T*(D + H), T*hc, hc },
    };
    for (const auto & pl : planes) {
        int64_t n_diff = 0, first = -1;
        double max_d = 0.0;
        for (int64_t i = 0; i < pl.n; ++i) {
            const float x = a[pl.off + i], y = b[pl.off + i];
            if (memcmp(&x, &y, sizeof(float)) != 0) {
                if (first < 0) {
                    first = i;
                }
                ++n_diff;
                max_d = std::max(max_d, (double) std::fabs(x - y));
            }
        }
        if (n_diff > 0) {
            fprintf(stderr, "    %s: %lld of %lld differ, max %.3g, first at token %lld element %lld (%.9g against %.9g)\n",
                    pl.name, (long long) n_diff, (long long) pl.n, max_d, (long long) (first / pl.per_token),
                    (long long) (first % pl.per_token), a[pl.off + first], b[pl.off + first]);
        }
    }
}

// ---- the read with the residual in BF16 (ggml_hc_mix_bf16) ----

// r and bo rounded to BF16 values, so that the f32 references read the same inputs as the BF16 form
problem make_problem_bf16(int64_t H, int64_t hc, int64_t LR, int64_t T, uint32_t seed) {
    problem p = make_problem(H, hc, LR, T, seed);
    for (auto * v : { &p.r, &p.bo }) {
        for (auto & x : *v) {
            x = ggml_bf16_to_fp32(ggml_fp32_to_bf16(x));
        }
    }
    return p;
}

// the BF16 form's result widened to the f32 form's three planes
std::vector<float> widen_bf16_result(const problem & p, int64_t T, const std::vector<uint8_t> & raw) {
    const int64_t H = p.H, hc = p.hc, D = hc*H;
    std::vector<float> res(T*(D + H + hc));
    const ggml_bf16_t * rb = (const ggml_bf16_t *) raw.data();
    for (int64_t i = 0; i < T*D; ++i) {
        res[i] = ggml_bf16_to_fp32(rb[i]);
    }
    memcpy(res.data() + T*D, raw.data() + T*D*sizeof(ggml_bf16_t), T*(H + hc)*sizeof(float));
    return res;
}

// one BF16 read over tokens [0, T) (chain false), or two in a chain (chain true: the first with the write of bo and inj,
// the second in place on the first's result with a second block output and the first's inject plane); the result of
// the last read in the f32 form's planes, and (chain) the first read's result in `first`. Empty when the backend does
// not take the op.
std::vector<float> run_bf16(ggml_backend_t be, const problem & p, int64_t T, bool write, bool chain,
        std::vector<float> * first = nullptr, const std::vector<float> * r_in = nullptr,
        const std::vector<float> * inj_in = nullptr, const std::vector<float> * bo_in = nullptr) {
    const int64_t H = p.H, hc = p.hc, D = hc*H;
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead_custom(256, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * r   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, hc, T);
    ggml_tensor * bo  = write ? ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, T) : nullptr;
    ggml_tensor * inj = write ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, T) : nullptr;
    ggml_tensor * bo2 = chain ? ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, H, T) : nullptr;
    ggml_tensor * wn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, hc);
    ggml_tensor * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, D, p.LR);
    ggml_tensor * sd = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, p.LR);
    ggml_tensor * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, p.LR, D);
    ggml_tensor * su = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
    ggml_tensor * wi = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, D, hc);

    ggml_tensor * out1 = ggml_hc_mix_bf16(ctx, r, bo, inj, wn, wd, sd, wu, su, wi, 1e-6f);
    ggml_tensor * out = out1;
    if (chain) {
        out = ggml_hc_mix_bf16(ctx, ggml_hc_mix_res(ctx, out1), bo2, ggml_hc_mix_inject(ctx, out1), wn, wd, sd, wu, su,
                wi, 1e-6f);
    }
    // the first read's planes, copied out before the second read overwrites them in place
    ggml_tensor * keep = chain && first ? ggml_cont(ctx, ggml_view_1d(ctx, out1, ggml_nelements(out1), 0)) : nullptr;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
    if (keep) {
        ggml_build_forward_expand(gf, keep);
    }
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    std::vector<ggml_bf16_t> b16(T*H);
    const std::vector<float> & rv = r_in ? *r_in : p.r;
    ggml_backend_tensor_set(r, rv.data(), 0, ggml_nbytes(r));
    if (write) {
        const std::vector<float> & bv = bo_in ? *bo_in : p.bo;
        for (int64_t i = 0; i < T*H; ++i) {
            b16[i] = ggml_fp32_to_bf16(bv[i]);
        }
        ggml_backend_tensor_set(bo, b16.data(), 0, ggml_nbytes(bo));
        const std::vector<float> & iv = inj_in ? *inj_in : p.inj;
        ggml_backend_tensor_set(inj, iv.data(), 0, ggml_nbytes(inj));
    }
    if (chain) {
        // the second block output: the first one reversed
        for (int64_t i = 0; i < T*H; ++i) {
            b16[i] = ggml_fp32_to_bf16(p.bo[T*H - 1 - i]);
        }
        ggml_backend_tensor_set(bo2, b16.data(), 0, ggml_nbytes(bo2));
    }
    ggml_backend_tensor_set(wn, p.wn.data(), 0, ggml_nbytes(wn));
    ggml_backend_tensor_set(wd, p.wd.data(), 0, ggml_nbytes(wd));
    ggml_backend_tensor_set(sd, p.sd.data(), 0, ggml_nbytes(sd));
    ggml_backend_tensor_set(wu, p.wu.data(), 0, ggml_nbytes(wu));
    ggml_backend_tensor_set(su, p.su.data(), 0, ggml_nbytes(su));
    ggml_backend_tensor_set(wi, p.wi.data(), 0, ggml_nbytes(wi));

    std::vector<float> res;
    if (ggml_backend_supports_op(be, out1) && (!chain || ggml_backend_supports_op(be, out))) {
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "bf16 graph compute failed\n");
            exit(1);
        }
        std::vector<uint8_t> raw(ggml_nbytes(out));
        ggml_backend_tensor_get(out, raw.data(), 0, raw.size());
        res = widen_bf16_result(p, T, raw);
        if (keep) {
            ggml_backend_tensor_get(keep, raw.data(), 0, raw.size());
            *first = widen_bf16_result(p, T, raw);
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

// the BF16 form: against the unfused ops on the CPU, its in-place chain against two separate reads, and a GPU backend
// that takes it (ggml-cuda with GGML_CUDA_BASALT_ON=hcprompt) against the CPU form
bool test_bf16(ggml_backend_t cpu, ggml_backend_t gpu) {
    bool ok = true;
    // the streams are rounded to BF16 after the write (half a BF16 step of the largest value: 2e-3 of it), the
    // activations quantized under one scale a token, the inject product read from the rounded streams
    const bounds lim = { 3e-2, 1e-2, 4e-3, 4e-3 };
    {
        worst wst;
        struct cpu_case { int64_t H, hc, LR, T; bool write; };
        const cpu_case cases[] = {
            {  64, 4,  16, 5, true  },
            {  64, 4,  16, 3, false },
            { 128, 2,  32, 4, true  },
            {2048, 4, 256, 3, true  },
            {2048, 4, 256, 2, false },
        };
        int seed = 300;
        for (const auto & c : cases) {
            const problem p = make_problem_bf16(c.H, c.hc, c.LR, c.T, seed++);
            const std::vector<float> a = run_bf16(cpu, p, c.T, c.write, false);
            const std::vector<float> b = run_unfused(cpu, p, c.write, true);
            if (a.empty()) {
                fprintf(stderr, "the CPU backend does not take the bf16 form\n");
                return false;
            }
            char what[96];
            snprintf(what, sizeof(what), "bf16 cpu op vs unfused (H %lld, hc %lld, rank %lld, %s)", (long long) c.H,
                    (long long) c.hc, (long long) c.LR, c.write ? "write" : "no write");
            ok = compare(what, p, c.T, true, a, b, lim, wst) && ok;
            if (!c.write && memcmp(a.data(), p.r.data(), c.T*c.hc*c.H*sizeof(float)) != 0) {
                // BF16 values in, no write: the streams come back as given
                fprintf(stderr, "%s: the streams changed without a write\n", what);
                ok = false;
            }
        }
        printf("bf16 cpu op vs unfused ops: mixed max %.3g rms %.3g (bounds 3e-2, 1e-2), streams %.3g (4e-3), inject %.3g (4e-3)\n",
                wst.mixed_max, wst.mixed_rms, wst.r_max, wst.inj_max);
    }
    // the in-place chain gives the bits of two separate reads
    auto chain_check = [&](ggml_backend_t be, const char * name, int64_t H, int64_t LR, int64_t T) {
        const problem p = make_problem_bf16(H, 4, LR, T, 400);
        std::vector<float> first;
        const std::vector<float> chained = run_bf16(be, p, T, true, true, &first);
        if (chained.empty()) {
            return false;
        }
        const int64_t D = 4*H;
        const std::vector<float> one = run_bf16(be, p, T, true, false);
        if (one != first) {
            fprintf(stderr, "%s: the chain's first read differs from the read alone\n", name);
            report_diff(p, T, first, one);
            ok = false;
        }
        std::vector<float> r2(first.begin(), first.begin() + T*D);
        std::vector<float> inj2(first.begin() + T*(D + H), first.begin() + T*(D + H + 4));
        std::vector<float> bo2(T*H);
        for (int64_t i = 0; i < T*H; ++i) {
            bo2[i] = p.bo[T*H - 1 - i];
        }
        const std::vector<float> two = run_bf16(be, p, T, true, false, nullptr, &r2, &inj2, &bo2);
        if (two != chained) {
            fprintf(stderr, "%s: the in-place second read differs from the same read alone\n", name);
            report_diff(p, T, chained, two);
            ok = false;
        }
        printf("%s: the in-place chain of two reads (T %lld) matches two separate reads: %s\n", name, (long long) T,
                one == first && two == chained ? "yes" : "NO");
        return true;
    };
    chain_check(cpu, "bf16 cpu", 64, 16, 5);
    chain_check(cpu, "bf16 cpu", 2048, 256, 3);

    if (gpu != nullptr) {
        // the kernels' fast exp and rsqrt against the reference's: a written value may land one BF16 step apart
        const bounds glim = { 3e-2, 1e-2, 8e-3, 1e-4 };
        worst wst;
        struct gpu_case { int64_t T; bool write; };
        const gpu_case cases[] = { {1, true}, {17, false}, {513, true}, {1100, true}, {2051, true} };
        bool taken = true;
        int seed = 500;
        for (const auto & c : cases) {
            const problem p = make_problem_bf16(2048, 4, 256, c.T, seed++);
            const std::vector<float> g = run_bf16(gpu, p, c.T, c.write, false);
            if (g.empty()) {
                taken = false;
                break;
            }
            const std::vector<float> ref = run_bf16(cpu, p, c.T, c.write, false);
            char what[64];
            snprintf(what, sizeof(what), "bf16 gpu vs cpu op (%s)", c.write ? "write" : "no write");
            ok = compare(what, p, c.T, true, g, ref, glim, wst) && ok;
        }
        if (!taken) {
            printf("bf16 gpu: skipped (the GPU backend does not take the bf16 form; ggml-cuda takes it with "
                    "GGML_CUDA_BASALT_ON=hcprompt)\n");
        } else {
            printf("bf16 gpu vs cpu op: mixed max %.3g rms %.3g (bounds 3e-2, 1e-2), streams %.3g (8e-3), inject %.3g (1e-4)\n",
                    wst.mixed_max, wst.mixed_rms, wst.r_max, wst.inj_max);
            chain_check(gpu, "bf16 gpu", 2048, 256, 600);
        }
    } else {
        printf("bf16 gpu: skipped (no GPU backend)\n");
    }
    return ok;
}

} // namespace

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 8);

    bool ok = true;

    // the CPU op against the unfused ops
    {
        const bounds lim = { 3e-2, 1e-2, 2e-6, 1e-4 };
        worst wst;
        struct cpu_case { int64_t H, hc, LR, T; bool write, inject; };
        const cpu_case cases[] = {
            {  64, 4,  16, 5, true,  true  },
            {  64, 4,  16, 3, false, true  },
            {  64, 4,  16, 2, true,  false },
            { 128, 2,  32, 4, true,  true  },
            {2048, 4, 256, 3, true,  true  },
            {2048, 4, 256, 1, false, true  },
        };
        int seed = 1;
        for (const auto & c : cases) {
            const problem p = make_problem(c.H, c.hc, c.LR, c.T, seed++);
            const std::vector<float> a = run_op(cpu, p, 0, c.T, c.write, c.inject);
            const std::vector<float> b = run_unfused(cpu, p, c.write, c.inject);
            if (a.empty()) {
                fprintf(stderr, "the CPU backend does not take the op\n");
                return 1;
            }
            char what[96];
            snprintf(what, sizeof(what), "cpu op vs unfused (H %lld, hc %lld, rank %lld, %s, %s)", (long long) c.H,
                    (long long) c.hc, (long long) c.LR, c.write ? "write" : "no write", c.inject ? "inject" : "no inject");
            ok = compare(what, p, c.T, c.inject, a, b, lim, wst) && ok;
            if (!c.write) {
                // no write: the streams come back as given
                if (memcmp(a.data(), p.r.data(), c.T*c.hc*c.H*sizeof(float)) != 0) {
                    fprintf(stderr, "%s: the streams changed without a write\n", what);
                    ok = false;
                }
            }
        }
        printf("cpu op vs unfused ops: mixed max %.3g rms %.3g (bounds 3e-2, 1e-2), streams %.3g (2e-6), inject %.3g (1e-4)\n",
                wst.mixed_max, wst.mixed_rms, wst.r_max, wst.inj_max);
    }

    // a GPU backend that takes the op against the CPU op
    ggml_backend_dev_t gdev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gdev = d;
            break;
        }
    }
    ggml_backend_t gpu = gdev ? ggml_backend_dev_init(gdev, nullptr) : nullptr;
    if (gpu == nullptr) {
        printf("gpu: skipped (no GPU backend)\n");
        ok = test_bf16(cpu, nullptr) && ok;
    } else {
        const bounds lim = { 3e-2, 1e-2, 2e-6, 1e-5 };
        worst wst;
        struct gpu_case { int64_t T; bool write, inject; };
        const gpu_case cases[] = {
            {1, true, true}, {2, true, true}, {3, false, true}, {4, true, false}, {16, true, true}, {520, true, true},
        };
        bool taken = true;
        int seed = 100;
        for (const auto & c : cases) {
            const problem p = make_problem(2048, 4, 256, c.T, seed++);
            const std::vector<float> g = run_op(gpu, p, 0, c.T, c.write, c.inject);
            if (g.empty()) {
                taken = false;
                break;
            }
            const std::vector<float> ref = run_op(cpu, p, 0, c.T, c.write, c.inject);
            char what[64];
            snprintf(what, sizeof(what), "gpu vs cpu op (%s, %s)", c.write ? "write" : "no write",
                    c.inject ? "inject" : "no inject");
            ok = compare(what, p, c.T, c.inject, g, ref, lim, wst) && ok;
            if (c.T == 16) {
                // the same window twice gives the same bits
                const std::vector<float> g2 = run_op(gpu, p, 0, c.T, c.write, c.inject);
                if (g2 != g) {
                    fprintf(stderr, "gpu: the 16-token window differs between two runs\n");
                    report_diff(p, c.T, g2, g);
                    ok = false;
                }
                // a token's bits do not depend on its window
                for (int64_t t = 0; t < c.T; ++t) {
                    const std::vector<float> alone = run_op(gpu, p, t, 1, c.write, c.inject);
                    const std::vector<float> in_window = slice(p, g, t, 1);
                    if (alone != in_window) {
                        fprintf(stderr, "gpu: token %lld of the 16-token window differs from the token alone\n",
                                (long long) t);
                        report_diff(p, 1, alone, in_window);
                        ok = false;
                    }
                }
                // a window of 17 (two up tiles of 16 columns): its tokens 14 to 16 against the 16-token window and
                // the token alone
                const problem p17 = make_problem(2048, 4, 256, 17, 200);
                const std::vector<float> g17 = run_op(gpu, p17, 0, 17, c.write, c.inject);
                for (int64_t t = 14; t < 17; ++t) {
                    const std::vector<float> alone = run_op(gpu, p17, t, 1, c.write, c.inject);
                    if (alone != slice(p17, g17, t, 1)) {
                        fprintf(stderr, "gpu: token %lld of a 17-token window differs from the token alone\n",
                                (long long) t);
                        report_diff(p17, 1, alone, slice(p17, g17, t, 1));
                        ok = false;
                    }
                }
            }
        }
        if (!taken) {
            printf("gpu: skipped (%s does not take the op; ggml-cuda takes it unless GGML_CUDA_BASALT_OFF=hcmix)\n",
                    ggml_backend_dev_name(gdev));
        } else {
            printf("gpu vs cpu op: mixed max %.3g rms %.3g (bounds 3e-2, 1e-2), streams %.3g (2e-6), inject %.3g (1e-5)\n",
                    wst.mixed_max, wst.mixed_rms, wst.r_max, wst.inj_max);
        }
        ok = test_bf16(cpu, gpu) && ok;
        ggml_backend_free(gpu);
    }

    ggml_backend_free(cpu);

    printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}

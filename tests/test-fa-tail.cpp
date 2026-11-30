// FLASH_ATTN_EXT with an exact tail (ggml_flash_attn_ext_add_tail) on the CPU backend.
//
// The op attends over two K/V sources in one softmax: the rows of k/v (any type the CPU supports, here the
// quantized KV cache types) and the F16 rows of k_tail/v_tail, with one mask whose columns are the k/v rows followed
// by the tail rows. Checked here:
//   1. tail columns all masked: bit-identical to a plain FLASH_ATTN_EXT over k/v,
//   2. k/v columns all masked: bit-identical to a plain FLASH_ATTN_EXT over the tail rows (an F16 cache),
//   3. random masks over both: against a double-precision reference that reads the rows as the CPU does
//      (dequantized body rows against Q converted to the body's vec-dot type, F16 tail rows against Q in F16),
//   4. the same with attention sinks.
// Written for the exact KV tail (docs/development/kv-exact-tail.md).

#include "ggml.h"
#include "ggml-cpu.h"

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;

struct fa_case {
    ggml_type type_k;
    ggml_type type_v;
    int64_t D;
    int64_t n_q;
    int64_t n_head;
    int64_t n_head_kv;
    int64_t n_kv;
    int64_t n_tail;
    int64_t ne3;
    float   softcap;
    bool    sinks;
};

static std::string case_name(const fa_case & c) {
    char buf[256];
    snprintf(buf, sizeof(buf), "K=%s V=%s D=%" PRId64 " nq=%" PRId64 " h=%" PRId64 "/%" PRId64 " kv=%" PRId64 " tail=%" PRId64 " ne3=%" PRId64 " softcap=%g sinks=%d",
            ggml_type_name(c.type_k), ggml_type_name(c.type_v), c.D, c.n_q, c.n_head, c.n_head_kv, c.n_kv, c.n_tail, c.ne3, c.softcap, c.sinks);
    return buf;
}

static void fill_rows(ggml_tensor * t, std::mt19937 & rng, std::vector<float> & f32) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int64_t n_per_row = t->ne[0];
    const int64_t nrows     = ggml_nrows(t);
    f32.resize(n_per_row*nrows);
    for (auto & x : f32) {
        x = nd(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        memcpy(t->data, f32.data(), f32.size()*sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(f32.data(), (ggml_fp16_t *) t->data, f32.size());
    } else {
        ggml_quantize_chunk(t->type, f32.data(), t->data, 0, nrows, n_per_row, nullptr);
    }
}

// row r of a 4D tensor [ne0, ne1, ne2, ne3] (contiguous) as f32, as the CPU reads it
static std::vector<float> row_f32(const ggml_tensor * t, int64_t i1, int64_t i2, int64_t i3) {
    std::vector<float> out(t->ne[0]);
    const char * p = (const char *) t->data + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), p, t->ne[0]*sizeof(float));
    } else {
        ggml_get_type_traits(t->type)->to_float(p, out.data(), t->ne[0]);
    }
    return out;
}

// q as the CPU dot product sees it: converted to vec_dot_type and back
static std::vector<float> q_as(const float * q, int64_t D, ggml_type vec_dot_type) {
    std::vector<float> out(q, q + D);
    if (vec_dot_type == GGML_TYPE_F32) {
        return out;
    }
    std::vector<uint8_t> tmp(ggml_row_size(vec_dot_type, D));
    ggml_get_type_traits_cpu(vec_dot_type)->from_float(q, tmp.data(), D);
    ggml_get_type_traits(vec_dot_type)->to_float(tmp.data(), out.data(), D);
    return out;
}

static bool bit_equal(const ggml_tensor * a, const ggml_tensor * b) {
    return ggml_nbytes(a) == ggml_nbytes(b) && memcmp(a->data, b->data, ggml_nbytes(a)) == 0;
}

static void check(bool ok, const std::string & what) {
    printf("  %-60s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) {
        g_fail++;
    }
}

static void run_case(const fa_case & c, uint32_t seed) {
    printf("%s\n", case_name(c).c_str());

    ggml_init_params ip = { 256u*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    std::mt19937 rng(seed);

    const int64_t n_cols = c.n_kv + c.n_tail;

    ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.D, c.n_q,    c.n_head,    c.ne3);
    ggml_tensor * k  = ggml_new_tensor_4d(ctx, c.type_k,      c.D, c.n_kv,   c.n_head_kv, c.ne3);
    ggml_tensor * v  = ggml_new_tensor_4d(ctx, c.type_v,      c.D, c.n_kv,   c.n_head_kv, c.ne3);
    ggml_tensor * kt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.D, c.n_tail, c.n_head_kv, c.ne3);
    ggml_tensor * vt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.D, c.n_tail, c.n_head_kv, c.ne3);
    ggml_tensor * sk = c.sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.n_head) : nullptr;

    std::vector<float> tmp;
    fill_rows(q,  rng, tmp);
    fill_rows(k,  rng, tmp);
    fill_rows(v,  rng, tmp);
    fill_rows(kt, rng, tmp);
    fill_rows(vt, rng, tmp);
    if (sk) {
        fill_rows(sk, rng, tmp);
    }

    // masks: [n_cols, n_q, 1, ne3]
    auto make_mask = [&](int mode) {
        // mode 0: tail masked, 1: body masked, 2: random over both
        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_cols, c.n_q, 1, c.ne3);
        ggml_fp16_t * d = (ggml_fp16_t *) m->data;
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        for (int64_t i3 = 0; i3 < c.ne3; ++i3) {
            for (int64_t iq = 0; iq < c.n_q; ++iq) {
                bool any = false;
                for (int64_t col = 0; col < n_cols; ++col) {
                    const bool is_tail = col >= c.n_kv;
                    bool keep = ud(rng) < 0.6f;
                    if (mode == 0 && is_tail)  keep = false;
                    if (mode == 1 && !is_tail) keep = false;
                    // ALiBi-like finite values on kept columns
                    const float val = keep ? -0.25f*ud(rng) : -INFINITY;
                    d[(i3*c.n_q + iq)*n_cols + col] = ggml_fp32_to_fp16(val);
                    any = any || keep;
                }
                if (!any) {
                    const int64_t col = mode == 0 ? 0 : c.n_kv;
                    d[(i3*c.n_q + iq)*n_cols + col] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }
        return m;
    };

    const float scale = 1.0f/sqrtf((float) c.D);

    auto fa_tail = [&](ggml_tensor * mask) {
        ggml_tensor * r = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, c.softcap);
        ggml_flash_attn_ext_add_sinks(r, sk);
        ggml_flash_attn_ext_add_tail(r, kt, vt);
        ggml_prec_set_acc(r, GGML_PREC_F32);
        return r;
    };

    auto compute = [&](ggml_tensor * out) {
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_graph_compute_with_ctx(ctx, gf, 4);
    };

    // columns [c0, c0 + n) of a mask as a separate contiguous mask
    auto sub_mask = [&](ggml_tensor * m, int64_t c0, int64_t n) {
        ggml_tensor * s = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n, c.n_q, 1, c.ne3);
        for (int64_t r = 0; r < c.n_q*c.ne3; ++r) {
            memcpy((ggml_fp16_t *) s->data + r*n, (const ggml_fp16_t *) m->data + r*n_cols + c0, n*sizeof(ggml_fp16_t));
        }
        return s;
    };

    // 1. tail masked == plain FA over k/v
    {
        ggml_tensor * m   = make_mask(0);
        ggml_tensor * out = fa_tail(m);
        compute(out);
        ggml_tensor * ref = ggml_flash_attn_ext(ctx, q, k, v, sub_mask(m, 0, c.n_kv), scale, 0.0f, c.softcap);
        ggml_flash_attn_ext_add_sinks(ref, sk);
        ggml_prec_set_acc(ref, GGML_PREC_F32);
        compute(ref);
        check(bit_equal(out, ref), "tail masked: equal to FA over the body");
    }

    // 2. body masked == plain FA over the tail rows
    {
        ggml_tensor * m   = make_mask(1);
        ggml_tensor * out = fa_tail(m);
        compute(out);
        ggml_tensor * ref = ggml_flash_attn_ext(ctx, q, kt, vt, sub_mask(m, c.n_kv, c.n_tail), scale, 0.0f, c.softcap);
        ggml_flash_attn_ext_add_sinks(ref, sk);
        ggml_prec_set_acc(ref, GGML_PREC_F32);
        compute(ref);
        check(bit_equal(out, ref), "body masked: equal to FA over the tail (F16 cache)");
    }

    // 3. mixed masks against a double-precision reference
    {
        ggml_tensor * m   = make_mask(2);
        ggml_tensor * out = fa_tail(m);
        compute(out);

        const ggml_type vdt_k   = ggml_get_type_traits_cpu(c.type_k)->vec_dot_type;
        const ggml_type vdt_f16 = ggml_get_type_traits_cpu(GGML_TYPE_F16)->vec_dot_type;

        double max_err = 0.0;
        double max_ref = 0.0;

        for (int64_t i3 = 0; i3 < c.ne3; ++i3) {
            for (int64_t h = 0; h < c.n_head; ++h) {
                const int64_t hk = h / (c.n_head / c.n_head_kv);
                for (int64_t iq = 0; iq < c.n_q; ++iq) {
                    const float * pq = (const float *) ((const char *) q->data + iq*q->nb[1] + h*q->nb[2] + i3*q->nb[3]);
                    const std::vector<float> qb = q_as(pq, c.D, vdt_k);
                    const std::vector<float> qt = q_as(pq, c.D, vdt_f16);
                    const ggml_fp16_t * mrow = (const ggml_fp16_t *) m->data + (i3*c.n_q + iq)*n_cols;

                    std::vector<double> logit(n_cols, -INFINITY);
                    double mx = -INFINITY;
                    for (int64_t col = 0; col < n_cols; ++col) {
                        const float mv = ggml_fp16_to_fp32(mrow[col]);
                        if (mv == -INFINITY) {
                            continue;
                        }
                        const bool is_tail = col >= c.n_kv;
                        const std::vector<float> kr = is_tail ? row_f32(kt, col - c.n_kv, hk, i3) : row_f32(k, col, hk, i3);
                        const std::vector<float> & qq = is_tail ? qt : qb;
                        double s = 0.0;
                        for (int64_t d = 0; d < c.D; ++d) {
                            s += (double) qq[d]*kr[d];
                        }
                        s *= scale;
                        if (c.softcap != 0.0f) {
                            s = c.softcap*tanh(s/c.softcap);
                        }
                        s += mv;
                        logit[col] = s;
                        mx = std::max(mx, s);
                    }
                    if (sk) {
                        mx = std::max(mx, (double) ((const float *) sk->data)[h]);
                    }
                    double sum = 0.0;
                    std::vector<double> acc(c.D, 0.0);
                    for (int64_t col = 0; col < n_cols; ++col) {
                        if (logit[col] == -INFINITY) {
                            continue;
                        }
                        const double p = exp(logit[col] - mx);
                        sum += p;
                        const bool is_tail = col >= c.n_kv;
                        const std::vector<float> vr = is_tail ? row_f32(vt, col - c.n_kv, hk, i3) : row_f32(v, col, hk, i3);
                        for (int64_t d = 0; d < c.D; ++d) {
                            acc[d] += p*vr[d];
                        }
                    }
                    if (sk) {
                        sum += exp(((const float *) sk->data)[h] - mx);
                    }
                    // dst is [D, n_head, n_q, ne3]
                    const float * po = (const float *) ((const char *) out->data + h*out->nb[1] + iq*out->nb[2] + i3*out->nb[3]);
                    for (int64_t d = 0; d < c.D; ++d) {
                        const double r = acc[d]/sum;
                        max_err = std::max(max_err, std::fabs(r - po[d]));
                        max_ref = std::max(max_ref, std::fabs(r));
                    }
                }
            }
        }
        char buf[128];
        snprintf(buf, sizeof(buf), "mixed masks: max err %.2e (max |ref| %.2f)", max_err, max_ref);
        check(max_err <= 2e-5*std::max(1.0, max_ref), buf);
    }

    ggml_free(ctx);
}

int main() {
    ggml_cpu_init();

    const ggml_type types[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO4_0, GGML_TYPE_F16 };

    uint32_t seed = 1;
    for (ggml_type tk : types) {
        for (ggml_type tv : types) {
            // the body types the KV cache uses: equal pairs plus mixed q8_0 / turbo pairs
            if (tk != tv && !(tk == GGML_TYPE_Q8_0 || tv == GGML_TYPE_Q8_0)) {
                continue;
            }
            run_case({ tk, tv, 128, 3, 4, 2, 96, 40, 1, 0.0f, false }, seed++);
        }
    }
    // streams, sinks, softcap, GQA 1 and a single query
    run_case({ GGML_TYPE_Q8_0,     GGML_TYPE_Q8_0,     128, 2, 4, 4, 64, 32, 2, 0.0f,  true  }, seed++);
    run_case({ GGML_TYPE_Q4_0,     GGML_TYPE_Q4_0,     64,  1, 8, 2, 256, 64, 1, 30.0f, false }, seed++);
    run_case({ GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0, 256, 5, 6, 2, 128, 128, 1, 0.0f, true  }, seed++);

    printf("%s\n", g_fail == 0 ? "OK" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}

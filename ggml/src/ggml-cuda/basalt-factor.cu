// Fork addition on Basalt's frame (round K of the Basalt port): the binary-factor (S1_32) routed experts of a decode
// window; see basalt-factor.cuh. Written for the fork by an AI agent (Claude Opus 5.5). What is Basalt's here is the
// frame (iq_kernels.cu, native_expert_grouped): the pairs grouped by expert, a group's rows one warp each with the weight
// words decoded once and applied to every entry of the group (native_gu_multi_kernel), the groups strided over the
// grid's y, q8_1 activations. What is new: the sign rows (S1_32 has no Basalt format), the second product of each bank
// (a factor bank is V then U), the per-expert scale vectors, and the sub-warp rows for the short rank rows.

#include "basalt-factor.cuh"
#include "basalt-wgemm.cuh"

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

int ggml_cuda_basalt_try_factor(ggml_backend_cuda_context &, ggml_cgraph *, int) { return 0; }

#else

#include "basalt-plan.cuh"
#include "vecdotq.cuh"
#include "ggml-impl.h"

#include <algorithm>

namespace {

// 32 signs as +-1 bytes in eight int32 words, in the order of the q8_1 block's words: vec_dot_s1_32_q8_1's unpacking
// (vecdotq.cuh), done once per weight word for every entry of a group
struct factor_signs {
    int v[8];
};

__device__ __forceinline__ factor_signs factor_load(uint32_t qs) {
    factor_signs w;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int q = (int) (qs >> (16*j));
        const int n0 = __byte_perm(0x11100100, 0x11100100, q >> 0);
        const int n1 = __byte_perm(0x11100100, 0x11100100, q >> 2);
        const int s0 = __byte_perm(0x01FF, 0x01FF, n0 >>  0);
        const int s1 = __byte_perm(0x01FF, 0x01FF, n1 >>  0);
        const int s2 = __byte_perm(0x01FF, 0x01FF, n0 >> 16);
        const int s3 = __byte_perm(0x01FF, 0x01FF, n1 >> 16);
        w.v[4*j + 0] = __byte_perm(s0, s1, 0x5410);
        w.v[4*j + 1] = __byte_perm(s0, s1, 0x7632);
        w.v[4*j + 2] = __byte_perm(s2, s3, 0x5410);
        w.v[4*j + 3] = __byte_perm(s2, s3, 0x7632);
    }
    return w;
}

__device__ __forceinline__ float factor_apply(const factor_signs & w, const block_q8_1 * __restrict__ b) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sumi = ggml_cuda_dp4a(w.v[j], get_int_b4(b->qs, j), sumi);
    }
    return __low2float(b->ds) * (float) sumi;
}

__device__ __forceinline__ float factor_scale(const void * __restrict__ sc, bool f32, int64_t i) {
    return f32 ? ((const float *) sc)[i] : __half2float(((const half *) sc)[i]);
}

// One factor matrix (S1_32 rows of nb sign words, w_ld bytes apart, w_e bytes per expert) against the entries of every
// group: entry e's activation is the q8_1 row xq + e*nb, its result row out_map[e] (or e) of `out`, times the expert's
// output scale for the row when `sc` is given. LPR lanes a row (32, 16 or 8: the rank rows are 10-20 words), eight warps
// a block, NC entries a pass.
template <int LPR, int NC>
__global__ void __launch_bounds__(256) factor_rows_kernel(
        const char * __restrict__ w, int64_t w_ld, int64_t w_e, int n_rows, int nb,
        const void * __restrict__ sc, bool sc_f32, int64_t sc_e,
        const unsigned long long * __restrict__ grp, const int32_t * __restrict__ start,
        const int32_t * __restrict__ n_groups, const block_q8_1 * __restrict__ xq,
        float * __restrict__ out, int64_t out_ld, const int32_t * __restrict__ out_map) {
    static_assert(NC <= LPR, "lane c stores entry c");
    constexpr int RPW = 32 / LPR;
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) {
        return;
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int sub  = lane / LPR, l = lane % LPR;
    const int row  = (blockIdx.x*8 + warp)*RPW + sub;
    const bool live = row < n_rows;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int64_t ex = (int64_t) grp[g];
        const uint32_t * wr = (const uint32_t *) (w + ex*w_e + (int64_t) (live ? row : 0)*w_ld);
        const float s_out = sc != nullptr && live ? factor_scale(sc, sc_f32, ex*sc_e + row) : 1.0f;
        const int e0 = start[g], e1 = start[g + 1];
        for (int e = e0; e < e1; e += NC) {
            const int n = min(NC, e1 - e);
            float s[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                s[c] = 0.0f;
            }
            if (live) {
                for (int k = l; k < nb; k += LPR) {
                    const factor_signs ws = factor_load(wr[k]);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if (c < n) {
                            s[c] += factor_apply(ws, xq + (int64_t) (e + c)*nb + k);
                        }
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
#pragma unroll
                for (int o = LPR/2; o > 0; o >>= 1) {
                    s[c] += __shfl_xor_sync(0xffffffff, s[c], o);
                }
            }
            if (live) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < n && l == c) {
                        const int64_t r = out_map != nullptr ? out_map[e + c] : e + c;
                        out[r*out_ld + row] = s[c]*s_out;
                    }
                }
            }
        }
    }
}

// The entries' q8_1 rows of n values (n/32 blocks each), as ggml-cuda's quantize_q8_1 and Basalt's quantize_q8_1_rows
// make them: d = amax/127, q = round(v/d), ds = {d, sum of the values}. One warp a block, eight a CUDA block.
//   MODE 0: token tok[e]'s row of x (in + tok*in_ld) times the expert's s_pre (the gate-up bank's input)
//   MODE 1: row e of in (a bank's rank vector, for its second product)
//   MODE 2: SwiGLU of row e of in (n gate values, then n up values) times the expert's s_pre (the down bank's input)
template <int MODE>
__global__ void __launch_bounds__(256) factor_quant_kernel(
        const float * __restrict__ in, int64_t in_ld, int n, const void * __restrict__ sc, bool sc_f32, int64_t sc_e,
        const unsigned long long * __restrict__ grp, const int32_t * __restrict__ start,
        const int32_t * __restrict__ n_groups, const int32_t * __restrict__ tok, block_q8_1 * __restrict__ y) {
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) {
        return;
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nblk = n / 32;
    const int b = blockIdx.x*8 + warp;
    if (b >= nblk) {
        return; // the whole warp
    }
    const int j = b*32 + lane;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int64_t ex = (int64_t) grp[g];
        const float s = MODE == 1 ? 1.0f : factor_scale(sc, sc_f32, ex*sc_e + j);
        GGML_UNUSED(s); // MODE 1 has no scale
        for (int e = start[g]; e < start[g + 1]; ++e) {
            float v;
            if constexpr (MODE == 0) {
                v = s * in[(int64_t) tok[e]*in_ld + j];
            } else if constexpr (MODE == 1) {
                v = in[(int64_t) e*in_ld + j];
            } else {
                const float gt = in[(int64_t) e*in_ld + j];
                const float up = in[(int64_t) e*in_ld + n + j];
                v = gt/(1.0f + expf(-gt))*up*s;
            }
            float amax = fabsf(v), sum = v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
                sum += __shfl_xor_sync(0xffffffff, sum, o);
            }
            const float d = amax / 127;
            block_q8_1 * yb = y + (int64_t) e*nblk + b;
            yb->qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
            if (lane == 0) {
                yb->ds = make_half2(__float2half(d), __float2half(sum));
            }
        }
    }
}

struct factor_bank {
    const ggml_tensor * v  = nullptr; // sign(V)^T, S1_32 [n_in, r, n_expert]
    const ggml_tensor * u  = nullptr; // sign(U),   S1_32 [r, n_out, n_expert]
    const ggml_tensor * sp = nullptr; // s_pre table [n_in, n_expert] (F16 or F32)
    const ggml_tensor * so = nullptr; // s_post table [n_out, n_expert]
};

struct factor_match {
    factor_bank gu, dn;
    const ggml_tensor * x   = nullptr; // [n_embd, 1, T]
    const ggml_tensor * ids = nullptr; // [n_used, T]
    ggml_tensor       * out = nullptr; // [n_embd, n_used, T]
    int last = -1;
};

} // namespace

static bool factor_is_view(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
        t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE;
}

// t through reshapes (and a contiguous copy, for the ids) to the tensor it shows
static const ggml_tensor * factor_base(const ggml_tensor * t) {
    while (t != nullptr && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_CONT)) {
        t = t->src[0];
    }
    return t;
}

// a gathered scale: GET_ROWS of a [n, n_expert] table of F16 or F32 rows by the flattened ids
static const ggml_tensor * factor_scale_table(const ggml_tensor * gr, const ggml_tensor * ids, int64_t n, int64_t n_e) {
    const ggml_tensor * tab = gr->src[0];
    if (gr->op != GGML_OP_GET_ROWS || factor_base(gr->src[1]) != ids) {
        return nullptr;
    }
    if ((tab->type != GGML_TYPE_F16 && tab->type != GGML_TYPE_F32) || tab->ne[0] != n || tab->ne[1] != n_e ||
            tab->ne[2] != 1 || tab->ne[3] != 1 || tab->nb[0] != ggml_type_size(tab->type) ||
            tab->nb[1] % tab->nb[0] != 0) {
        return nullptr;
    }
    return tab;
}

// MUL(a, b) where one side is the reshaped gather `gr` and the other is returned
static const ggml_tensor * factor_mul_other(const ggml_tensor * mul, const ggml_tensor * gr) {
    if (mul->op != GGML_OP_MUL) {
        return nullptr;
    }
    if (factor_base(mul->src[1]) == gr) {
        return mul->src[0];
    }
    if (factor_base(mul->src[0]) == gr) {
        return mul->src[1];
    }
    return nullptr;
}

static bool factor_signs_ok(const ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t n_e) {
    return t->type == GGML_TYPE_S1_32 && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == n_e && t->ne[3] == 1 &&
        ne0 % 32 == 0 && t->nb[1] == ne0/32*sizeof(uint32_t) && t->nb[2] % sizeof(uint32_t) == 0 &&
        ((uintptr_t) t->data & 3) == 0;
}

static bool factor_mmid_ok(const ggml_tensor * mm, const ggml_tensor * ids) {
    const ggml_prec p = ggml_prec_get_src(mm, 1);
    return mm->op == GGML_OP_MUL_MAT_ID && mm->src[2] == ids && ggml_get_src_scale(mm, 0) == nullptr &&
        ggml_get_src_scale(mm, 1) == nullptr && (p == GGML_PREC_UNDEFINED || p == GGML_PREC_Q8);
}

static bool factor_find(const ggml_cgraph * cgraph, int i, factor_match & m) {
    // the 13 computing nodes of the pattern, with views and copies of the ids between them
    static constexpr ggml_op ops[13] = {
        GGML_OP_GET_ROWS, GGML_OP_MUL, GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GET_ROWS, GGML_OP_MUL,
        GGML_OP_GLU, GGML_OP_GET_ROWS, GGML_OP_MUL, GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GET_ROWS, GGML_OP_MUL,
    };
    const ggml_tensor * nd[13];
    int n = 0, last = -1;
    for (int j = i; j < cgraph->n_nodes && n < 13; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (factor_is_view(t) || (n > 0 && t->op == GGML_OP_CONT && t->src[0]->type == GGML_TYPE_I32)) {
            continue;
        }
        if (t->op != ops[n] || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        nd[n++] = t;
        last = j;
    }
    if (n < 13) {
        return false;
    }
    const ggml_tensor * z_gu  = nd[2];
    const ggml_tensor * y_gu  = nd[3];
    const ggml_tensor * gu    = nd[5];
    const ggml_tensor * glu   = nd[6];
    const ggml_tensor * z_dn  = nd[9];
    const ggml_tensor * y_dn  = nd[10];
    ggml_tensor       * out   = cgraph->nodes[last];
    const ggml_tensor * ids   = z_gu->src[2];

    // the banks' sign matrices and the shapes they give
    const ggml_tensor * v_gu = z_gu->src[0], * u_gu = y_gu->src[0], * v_dn = z_dn->src[0], * u_dn = y_dn->src[0];
    const int64_t n_embd = v_gu->ne[0], r_gu = v_gu->ne[1], n_e = v_gu->ne[2];
    const int64_t n_ff2  = u_gu->ne[1], n_ff = n_ff2/2, r_dn = v_dn->ne[1];
    if (ids == nullptr || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    const int64_t n_used = ids->ne[0], T = ids->ne[1];
    if (T < 1 || T > k_basalt_experts_max_tokens || n_used*T > k_basalt_experts_max_pairs) {
        return false;
    }
    if (!factor_signs_ok(v_gu, n_embd, r_gu, n_e) || !factor_signs_ok(u_gu, r_gu, n_ff2, n_e) || n_ff2 % 64 != 0 ||
            !factor_signs_ok(v_dn, n_ff, r_dn, n_e) || !factor_signs_ok(u_dn, r_dn, n_embd, n_e)) {
        return false;
    }
    if (!factor_mmid_ok(z_gu, ids) || !factor_mmid_ok(y_gu, ids) || !factor_mmid_ok(z_dn, ids) || !factor_mmid_ok(y_dn, ids) ||
            y_gu->src[1] != z_gu || y_dn->src[1] != z_dn) {
        return false;
    }

    // the scale gathers and their multiplies
    const ggml_tensor * sp_gu = factor_scale_table(nd[0], ids, n_embd, n_e);
    const ggml_tensor * so_gu = factor_scale_table(nd[4], ids, n_ff2, n_e);
    const ggml_tensor * sp_dn = factor_scale_table(nd[7], ids, n_ff, n_e);
    const ggml_tensor * so_dn = factor_scale_table(nd[11], ids, n_embd, n_e);
    if (sp_gu == nullptr || so_gu == nullptr || sp_dn == nullptr || so_dn == nullptr) {
        return false;
    }
    const ggml_tensor * x = factor_mul_other(nd[1], nd[0]);
    if (x == nullptr || z_gu->src[1] != nd[1] || factor_mul_other(gu, nd[4]) != y_gu ||
            factor_mul_other(nd[8], nd[7]) != glu || z_dn->src[1] != nd[8] || factor_mul_other(out, nd[11]) != y_dn) {
        return false;
    }
    // x: one F32 row per token, broadcast to its slots
    if (x->type != GGML_TYPE_F32 || x->ne[0] != n_embd || x->ne[1] != 1 || x->ne[2] != T || x->ne[3] != 1 ||
            x->nb[0] != sizeof(float) || x->nb[2] % sizeof(float) != 0) {
        return false;
    }
    // the SwiGLU of the two halves of the gate-up result, gate first, in its split form
    const ggml_tensor * g = glu->src[0], * u = glu->src[1];
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || u == nullptr || ggml_get_op_params_i32(glu, 1) != 0 ||
            g->op != GGML_OP_VIEW || u->op != GGML_OP_VIEW || g->src[0] != gu || u->src[0] != gu ||
            g->view_offs != 0 || u->view_offs != (size_t) n_ff*sizeof(float) || g->ne[0] != n_ff || u->ne[0] != n_ff ||
            g->nb[1] != gu->nb[1] || u->nb[1] != gu->nb[1] || g->nb[2] != gu->nb[2] || u->nb[2] != gu->nb[2]) {
        return false;
    }
    if (gu->type != GGML_TYPE_F32 || !ggml_is_contiguous(gu) || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) ||
            out->ne[0] != n_embd || out->ne[1] != n_used || out->ne[2] != T) {
        return false;
    }

    // nothing outside the nodes [i, last] reads a result inside them, the output aside
    for (int k = i; k < last; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        int uses = 0;
        for (int j = k + 1; j <= last; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                uses += cgraph->nodes[j]->src[s] == t;
            }
        }
        if (uses != ggml_node_get_use_count(cgraph, k)) {
            return false;
        }
    }

    m.gu  = { v_gu, u_gu, sp_gu, so_gu };
    m.dn  = { v_dn, u_dn, sp_dn, so_dn };
    m.x   = x;
    m.ids = ids;
    m.out = out;
    m.last = last;
    return true;
}

template <int LPR>
static void factor_rows_lpr(int nc, dim3 grid, cudaStream_t stream, const ggml_tensor * w, int n_rows, int nb,
        const ggml_tensor * sc, const unsigned long long * grp, const int32_t * start, const int32_t * ng,
        const block_q8_1 * xq, float * out, int64_t out_ld, const int32_t * out_map) {
    const void * scd   = sc != nullptr ? sc->data : nullptr;
    const bool   sc_f32 = sc != nullptr && sc->type == GGML_TYPE_F32;
    const int64_t sc_e = sc != nullptr ? (int64_t) (sc->nb[1]/sc->nb[0]) : 0;
    if (nc == 1) {
        factor_rows_kernel<LPR, 1><<<grid, 256, 0, stream>>>((const char *) w->data, (int64_t) w->nb[1], (int64_t) w->nb[2],
            n_rows, nb, scd, sc_f32, sc_e, grp, start, ng, xq, out, out_ld, out_map);
    } else {
        factor_rows_kernel<LPR, 4><<<grid, 256, 0, stream>>>((const char *) w->data, (int64_t) w->nb[1], (int64_t) w->nb[2],
            n_rows, nb, scd, sc_f32, sc_e, grp, start, ng, xq, out, out_ld, out_map);
    }
}

// one factor matrix: n_rows rows of K = nb*32 signs, LPR lanes a row from the row's length
static void factor_rows(int nc, int64_t cap_groups, cudaStream_t stream, const ggml_tensor * w, const ggml_tensor * sc,
        const unsigned long long * grp, const int32_t * start, const int32_t * ng, const block_q8_1 * xq, float * out,
        int64_t out_ld, const int32_t * out_map) {
    const int n_rows = (int) w->ne[1];
    const int nb     = (int) (w->ne[0]/32);
    const int lpr    = nb >= 32 ? 32 : nb >= 16 ? 16 : 8;
    const int rows_per_block = 8*(32/lpr);
    const dim3 grid((n_rows + rows_per_block - 1)/rows_per_block, (unsigned) cap_groups);
    switch (lpr) {
        case 32: factor_rows_lpr<32>(nc, grid, stream, w, n_rows, nb, sc, grp, start, ng, xq, out, out_ld, out_map); break;
        case 16: factor_rows_lpr<16>(nc, grid, stream, w, n_rows, nb, sc, grp, start, ng, xq, out, out_ld, out_map); break;
        default: factor_rows_lpr< 8>(nc, grid, stream, w, n_rows, nb, sc, grp, start, ng, xq, out, out_ld, out_map); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int MODE>
static void factor_quant(int64_t cap_groups, cudaStream_t stream, const float * in, int64_t in_ld, int n,
        const ggml_tensor * sc, const unsigned long long * grp, const int32_t * start, const int32_t * ng,
        const int32_t * tok, block_q8_1 * y) {
    const dim3 grid((n/32 + 7)/8, (unsigned) cap_groups);
    factor_quant_kernel<MODE><<<grid, 256, 0, stream>>>(in, in_ld, n, sc != nullptr ? sc->data : nullptr,
        sc != nullptr && sc->type == GGML_TYPE_F32, sc != nullptr ? (int64_t) (sc->nb[1]/sc->nb[0]) : 0, grp, start, ng,
        tok, y);
    CUDA_CHECK(cudaGetLastError());
}

int ggml_cuda_basalt_try_factor(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cgraph->nodes[i]->op != GGML_OP_GET_ROWS || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_DP4A ||
            ggml_cuda_basalt_named_off("factor")) {
        return 0;
    }
    factor_match m;
    if (!factor_find(cgraph, i, m)) {
        return 0;
    }
    const int64_t n_embd = m.gu.v->ne[0], r_gu = m.gu.v->ne[1], n_e = m.gu.v->ne[2];
    const int64_t n_ff   = m.gu.u->ne[1]/2, r_dn = m.dn.v->ne[1];
    const int     n_used = (int) m.ids->ne[0];
    const int     T      = (int) m.ids->ne[1];
    const int     P      = n_used*T;
    ggml_cuda_basalt_log_once("factor", "binary-factor experts on Basalt's frame: n_embd %lld, n_ff %lld, ranks %lld / %lld, "
        "%lld experts, %d tokens", (long long) n_embd, (long long) n_ff, (long long) r_gu, (long long) r_dn,
        (long long) n_e, T);

    cudaStream_t stream = ctx.stream();
    const int64_t cap_groups = std::min<int64_t>(P, n_e);
    const int nc = T == 1 ? 1 : 4;

    // the plan: groups by expert, grp[g] the expert's index (base 0, stride 1)
    ggml_cuda_pool_alloc<unsigned long long> grp(ctx.pool(), P + 2);
    ggml_cuda_pool_alloc<int32_t> start(ctx.pool(), P + 2);
    ggml_cuda_pool_alloc<int32_t> ng(ctx.pool(), 1);
    ggml_cuda_pool_alloc<int32_t> dst(ctx.pool(), P);
    ggml_cuda_pool_alloc<int32_t> tok(ctx.pool(), P);
    basalt_experts_plan<<<1, 256, 0, stream>>>((const int32_t *) m.ids->data, (int64_t) (m.ids->nb[1]/sizeof(int32_t)),
        n_used, P, nullptr, 1, grp.get(), start.get(), ng.get(), dst.get(), tok.get());
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_pool_alloc<block_q8_1> xq (ctx.pool(), (size_t) P*(n_embd/32));
    ggml_cuda_pool_alloc<float>      z1 (ctx.pool(), (size_t) P*r_gu);
    ggml_cuda_pool_alloc<block_q8_1> z1q(ctx.pool(), (size_t) P*(r_gu/32));
    ggml_cuda_pool_alloc<float>      gu (ctx.pool(), (size_t) P*2*n_ff);
    ggml_cuda_pool_alloc<block_q8_1> hq (ctx.pool(), (size_t) P*(n_ff/32));
    ggml_cuda_pool_alloc<float>      z2 (ctx.pool(), (size_t) P*r_dn);
    ggml_cuda_pool_alloc<block_q8_1> z2q(ctx.pool(), (size_t) P*(r_dn/32));

    // gate-up bank: s_pre * x, V, U * s_post
    factor_quant<0>(cap_groups, stream, (const float *) m.x->data, (int64_t) (m.x->nb[2]/sizeof(float)), (int) n_embd,
        m.gu.sp, grp.get(), start.get(), ng.get(), tok.get(), xq.get());
    factor_rows(nc, cap_groups, stream, m.gu.v, nullptr, grp.get(), start.get(), ng.get(), xq.get(), z1.get(), r_gu, nullptr);
    factor_quant<1>(cap_groups, stream, z1.get(), r_gu, (int) r_gu, nullptr, grp.get(), start.get(), ng.get(), tok.get(),
        z1q.get());
    factor_rows(nc, cap_groups, stream, m.gu.u, m.gu.so, grp.get(), start.get(), ng.get(), z1q.get(), gu.get(), 2*n_ff,
        nullptr);
    // SwiGLU * s_pre, then the down bank: V, U * s_post into the pairs' rows of the output
    factor_quant<2>(cap_groups, stream, gu.get(), 2*n_ff, (int) n_ff, m.dn.sp, grp.get(), start.get(), ng.get(), tok.get(),
        hq.get());
    factor_rows(nc, cap_groups, stream, m.dn.v, nullptr, grp.get(), start.get(), ng.get(), hq.get(), z2.get(), r_dn, nullptr);
    factor_quant<1>(cap_groups, stream, z2.get(), r_dn, (int) r_dn, nullptr, grp.get(), start.get(), ng.get(), tok.get(),
        z2q.get());
    factor_rows(nc, cap_groups, stream, m.dn.u, m.dn.so, grp.get(), start.get(), ng.get(), z2q.get(),
        (float *) m.out->data, n_embd, dst.get());

    return m.last - i + 1;
}

#endif // GGML_USE_HIP || GGML_USE_MUSA

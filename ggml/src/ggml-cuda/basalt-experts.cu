// Glue (round K1 of the Basalt port): a routed-expert FFN at decode widths, ggml's MUL_MAT_ID (gate) + MUL_MAT_ID (up)
// + GLU + MUL_MAT_ID (down), on Basalt's grouped expert kernel native_expert_grouped. Written for the fork; the
// kernels are Basalt's shared layer, unchanged (basalt/src/kernels/cuda/iq_kernels.cu, target ggml-basalt-kernels;
// src/basalt/PORTED.md). The plan kernel below is glue: it groups the (token, slot) pairs by expert as Basalt's
// moe_plan does (expert_plan.cu), for any number of experts (moe_plan takes at most 256; a MoE cache bank has more
// slots).

#include "basalt-experts.cuh"
#include "basalt-wgemm.cuh"

#if !defined(GGML_CUDA_BASALT)

int ggml_cuda_basalt_try_experts(ggml_backend_cuda_context &, ggml_cgraph *, int) { return 0; }

#else

#include "basalt/kernels/iq_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>

namespace bk = basalt::kernels;

// Basalt names the formats by their ggml type ids; these are the ids of the types its grouped kernel takes (is_iq in
// iq_kernels.cu), equal in the fork. Basalt's MXFP8 (46) has no ggml type.
static_assert(GGML_TYPE_Q5_0 == 6 && GGML_TYPE_Q5_1 == 7 && GGML_TYPE_Q8_0 == 8, "Basalt type ids");
static_assert(GGML_TYPE_Q2_K == 10 && GGML_TYPE_Q3_K == 11 && GGML_TYPE_Q4_K == 12 && GGML_TYPE_Q5_K == 13 &&
              GGML_TYPE_Q6_K == 14, "Basalt type ids");
static_assert(GGML_TYPE_IQ2_XXS == 16 && GGML_TYPE_IQ2_XS == 17 && GGML_TYPE_IQ3_XXS == 18 && GGML_TYPE_IQ1_S == 19 &&
              GGML_TYPE_IQ4_NL == 20 && GGML_TYPE_IQ3_S == 21 && GGML_TYPE_IQ2_S == 22 && GGML_TYPE_IQ4_XS == 23 &&
              GGML_TYPE_IQ1_M == 29, "Basalt type ids");
static_assert(GGML_TYPE_MXFP4 == 39 && GGML_TYPE_NVFP4 == 40 && GGML_TYPE_Q2_0 == 42, "Basalt type ids");

static bool basalt_expert_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ1_M:
        case GGML_TYPE_MXFP4: case GGML_TYPE_NVFP4: case GGML_TYPE_Q2_0:
            return true;
        default:
            return false;
    }
}

// a decode window: up to 16 tokens, at most 1024 (token, slot) pairs (the plan kernel's single block)
static constexpr int64_t k_basalt_experts_max_tokens = 16;
static constexpr int     k_basalt_experts_max_pairs  = 1024;

// The pairs p = t*n_used + k grouped by expert: group g is the g-th distinct expert in pair order, its entries the
// pairs that chose it, in pair order (moe_plan's order); ptr[g] its blob (base + e*stride), start[g] its first entry,
// and for entry i its pair dst[i] (the row of the down product's output) and its token tok[i]. Pairs with a negative
// id are left out. One block; O(P^2) for the P <= 1024 pairs of a decode window.
static __global__ void basalt_experts_plan(const int32_t * ids, int64_t ids_ld, int n_used, int P,
        const uint8_t * base, uint64_t stride, unsigned long long * ptr, int32_t * start, int32_t * n_groups,
        int32_t * dst, int32_t * tok) {
    __shared__ int32_t s_e[k_basalt_experts_max_pairs];
    __shared__ int32_t s_lead[k_basalt_experts_max_pairs];
    __shared__ int32_t s_ng;

    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        s_e[p] = ids[(int64_t) (p / n_used)*ids_ld + p % n_used];
    }
    __syncthreads();
    // the first pair with the same expert
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int32_t e = s_e[p];
        int lead = p;
        for (int q = 0; q < p; ++q) {
            if (s_e[q] == e) {
                lead = q;
                break;
            }
        }
        s_lead[p] = e < 0 ? -1 : lead;
    }
    if (threadIdx.x == 0) {
        s_ng = 0;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int lead = s_lead[p];
        if (lead < 0) {
            continue;
        }
        int g = 0, first = 0, rank = 0;
        for (int q = 0; q < P; ++q) {
            const int lq = s_lead[q];
            if (lq < 0) {
                continue;
            }
            g     += q < lead && lq == q;    // the groups before this pair's
            first += lq < lead;              // their entries
            rank  += q < p && lq == lead;    // this group's entries before this pair
        }
        const int i = first + rank;
        dst[i] = p;
        tok[i] = p / n_used;
        if (p == lead) {
            ptr[g]   = (unsigned long long) (base + (uint64_t) s_e[p]*stride);
            start[g] = first;
            atomicAdd(&s_ng, 1);
        }
    }
    __syncthreads();
    // the end of the last group, and unused entries pointing at a valid blob
    const int ng = s_ng;
    int n_valid = 0;
    for (int q = 0; q < P; ++q) {
        n_valid += s_lead[q] >= 0;
    }
    for (int g = ng + threadIdx.x; g < P + 2; g += blockDim.x) {
        start[g] = n_valid;
        if (g < P) {
            ptr[g] = (unsigned long long) base;
        }
    }
    if (threadIdx.x == 0) {
        n_groups[0] = ng;
    }
}

namespace {

struct basalt_experts_match {
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up   = nullptr;
    const ggml_tensor * glu  = nullptr;
    ggml_tensor       * down = nullptr;
    int last = -1; // index of the down product's node
    bk::NativeExpertLayout L;
};

}

static bool basalt_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
        t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE;
}

// the activation precision the graph asks of src1: Basalt's kernel reads q8_1 rows, as ggml-cuda's quantized paths do
// by default; a request above 8 bits (F32/F16/BF16) or 4-bit activations (GGML_PREC_Q4, the FP4 types on Blackwell)
// keeps ggml-cuda's path
static bool basalt_prec_q8(const ggml_tensor * mm) {
    const ggml_prec p = ggml_prec_get_src(mm, 1);
    return p == GGML_PREC_UNDEFINED || p == GGML_PREC_Q8;
}

// a weight scale on a MUL_MAT_ID: none, or for a NVFP4 matrix one per expert (the blob's tail holds the same values)
static bool basalt_scale_ok(const ggml_tensor * mm) {
    if (ggml_get_src_scale(mm, 1) != nullptr) {
        return false; // an activation scale
    }
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    if (mm->src[0]->type != GGML_TYPE_NVFP4) {
        return s == nullptr;
    }
    return s != nullptr && s->type == GGML_TYPE_F32 && ggml_nelements(s) == mm->src[0]->ne[2];
}

static bool basalt_experts_find(const ggml_cgraph * cgraph, int i, int cc, basalt_experts_match & m) {
    // the next three computing nodes after i, with only views between them
    int idx[4] = { i, -1, -1, -1 };
    int n = 1;
    for (int j = i + 1; j < cgraph->n_nodes && n < 4; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (basalt_is_view_or_noop(t)) {
            continue;
        }
        idx[n++] = j;
    }
    if (n < 4) {
        return false;
    }
    const ggml_tensor * a    = cgraph->nodes[idx[0]];
    const ggml_tensor * b    = cgraph->nodes[idx[1]];
    const ggml_tensor * glu  = cgraph->nodes[idx[2]];
    ggml_tensor       * down = cgraph->nodes[idx[3]];
    if (a->op != GGML_OP_MUL_MAT_ID || b->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU || down->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    // GLU in its split form, not swapped: h = act(gate) * up
    const ggml_glu_op gop = ggml_get_glu_op(glu);
    if ((gop != GGML_GLU_OP_SWIGLU && gop != GGML_GLU_OP_GEGLU) || glu->src[1] == nullptr || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const ggml_tensor * gate = glu->src[0] == a ? a : glu->src[0] == b ? b : nullptr;
    const ggml_tensor * up   = glu->src[1] == a ? a : glu->src[1] == b ? b : nullptr;
    if (gate == nullptr || up == nullptr || gate == up || down->src[1] != glu) {
        return false;
    }
    const ggml_tensor * ids = gate->src[2];
    if (up->src[2] != ids || down->src[2] != ids || gate->src[1] != up->src[1]) {
        return false;
    }

    const ggml_tensor * G = gate->src[0];
    const ggml_tensor * U = up->src[0];
    const ggml_tensor * D = down->src[0];
    const ggml_tensor * x = gate->src[1];
    if (!basalt_expert_type(G->type) || !basalt_expert_type(U->type) || !basalt_expert_type(D->type)) {
        return false;
    }
    const int64_t n_embd = G->ne[0], n_ff = G->ne[1], n_e = G->ne[2];
    const int64_t n_used = ids->ne[0], T = ids->ne[1];
    if (!ggml_are_same_shape(G, U) || D->ne[0] != n_ff || D->ne[1] != n_embd || D->ne[2] != n_e ||
            G->ne[3] != 1 || U->ne[3] != 1 || D->ne[3] != 1) {
        return false;
    }
    // x: one F32 row of n_embd per token, read by every slot (broadcast); ids: I32 [n_used, T]; the output F32 rows
    if (x->type != GGML_TYPE_F32 || x->ne[0] != n_embd || x->ne[1] != 1 || x->ne[2] != T || x->ne[3] != 1 ||
            x->nb[0] != sizeof(float) || x->nb[2] != n_embd*sizeof(float)) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            down->type != GGML_TYPE_F32 || !ggml_is_contiguous(down) || down->ne[0] != n_embd ||
            down->ne[1] != n_used || down->ne[2] != T || glu->ne[0] != n_ff) {
        return false;
    }
    if (T < 1 || T > k_basalt_experts_max_tokens || n_used*T > k_basalt_experts_max_pairs) {
        return false;
    }
    if (!basalt_scale_ok(gate) || !basalt_scale_ok(up) || !basalt_scale_ok(down) ||
            !basalt_prec_q8(gate) || !basalt_prec_q8(up) || !basalt_prec_q8(down)) {
        return false;
    }
    // the gate's type decides the scale tail (NVFP4); a NVFP4 up or down needs a NVFP4 gate's tail
    if ((U->type == GGML_TYPE_NVFP4 || D->type == GGML_TYPE_NVFP4) && G->type != GGML_TYPE_NVFP4) {
        return false;
    }
    if (!bk::native_expert_supported((int) G->type, (int) D->type, n_embd, n_ff, U->type == G->type ? -1 : (int) U->type)) {
        return false;
    }

    // Basalt's native expert blob: gate rows, up rows, down rows at fixed offsets, every expert nb[2] apart
    bk::NativeExpertLayout L = bk::native_expert_layout((int) G->type, (int) D->type, n_embd, n_ff, 0.0f,
        U->type == G->type ? -1 : (int) U->type);
    L.gelu = gop == GGML_GLU_OP_GEGLU;
    // gate and up rows of different types run only on the gu2 kernels, which take n_embd 2560 (gu2_usable in
    // basalt/src/kernels/cuda/gu2.cuh; native_expert_grouped exits otherwise)
    if (L.up_type != L.gu_type &&
            !(L.n_embd == 2560 && L.n_ff % 2 == 0 && L.gu_row % 4 == 0 && L.up_row % 4 == 0 && L.up_off % 4 == 0)) {
        return false;
    }
    const char * g0 = (const char *) G->data;
    if (G->nb[1] != L.gu_row || U->nb[1] != L.up_row || D->nb[1] != L.d_row ||
            G->nb[2] != U->nb[2] || G->nb[2] != D->nb[2] || G->nb[2] < L.bytes ||
            (const char *) U->data - g0 != (ptrdiff_t) L.up_off || (const char *) D->data - g0 != (ptrdiff_t) L.down_off) {
        return false;
    }
    if (((uintptr_t) g0 & 15) != 0 || (G->nb[2] & 15) != 0) {
        return false;
    }

    // nothing outside the pattern reads the gate, up or GLU results
    const ggml_op ops[] = { a->op, b->op, GGML_OP_GLU, GGML_OP_MUL_MAT_ID };
    const int outputs[] = { idx[3] };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 4, ops, outputs, 1)) {
        return false;
    }
    GGML_UNUSED(cc);

    m.gate = gate;
    m.up   = up;
    m.glu  = glu;
    m.down = down;
    m.last = idx[3];
    m.L    = L;
    return true;
}

int ggml_cuda_basalt_try_experts(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID || !ggml_cuda_basalt_on(cc, "experts")) {
        return 0;
    }
    basalt_experts_match m;
    if (!basalt_experts_find(cgraph, i, cc, m)) {
        return 0;
    }
    // GGML_CUDA_BASALT_LOG=1: say once that the mechanism runs (tests check for this line)
    static const bool log_on = [] { const char * e = getenv("GGML_CUDA_BASALT_LOG"); return e != nullptr && atoi(e) != 0; }();
    static std::atomic<bool> logged{false};
    if (log_on && !logged.exchange(true)) {
        GGML_LOG_INFO("%s: Basalt grouped experts: gate %s, up %s, down %s, %lld x %lld, %lld experts\n", __func__,
            ggml_type_name(m.gate->src[0]->type), ggml_type_name(m.up->src[0]->type), ggml_type_name(m.down->src[0]->type),
            (long long) m.gate->src[0]->ne[0], (long long) m.gate->src[0]->ne[1], (long long) m.gate->src[0]->ne[2]);
    }

    const ggml_tensor * G   = m.gate->src[0];
    const ggml_tensor * x   = m.gate->src[1];
    const ggml_tensor * ids = m.gate->src[2];
    const int64_t n_embd = G->ne[0];
    const int     n_used = (int) ids->ne[0];
    const int     T      = (int) ids->ne[1];
    const int     P      = n_used*T;
    cudaStream_t stream  = ctx.stream();

    // the tokens' activations as q8_1 rows (Basalt's quantizer, the llama.cpp CUDA contract)
    ggml_cuda_pool_alloc<char> xq(ctx.pool(), (size_t) T*(n_embd/32)*36);
    bk::quantize_q8_1_rows((const float *) x->data, T, n_embd, xq.get(), stream);

    // the plan: groups by expert
    ggml_cuda_pool_alloc<unsigned long long> ptr(ctx.pool(), P + 2);
    ggml_cuda_pool_alloc<int32_t> start(ctx.pool(), P + 2);
    ggml_cuda_pool_alloc<int32_t> n_groups(ctx.pool(), 1);
    ggml_cuda_pool_alloc<int32_t> dst(ctx.pool(), P);
    ggml_cuda_pool_alloc<int32_t> tok(ctx.pool(), P);
    basalt_experts_plan<<<1, 256, 0, stream>>>((const int32_t *) ids->data, (int64_t) (ids->nb[1]/sizeof(int32_t)), n_used, P,
        (const uint8_t *) G->data, (uint64_t) G->nb[2], ptr.get(), start.get(), n_groups.get(), dst.get(), tok.get());
    CUDA_CHECK(cudaGetLastError());

    const int64_t cap_groups = std::min<int64_t>(P, G->ne[2]);
    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), bk::native_expert_scratch_bytes(m.L, P));
    bk::native_expert_grouped(m.L, ptr.get(), start.get(), n_groups.get(), dst.get(), tok.get(), cap_groups, P, xq.get(),
        scratch.get(), (float *) m.down->data, stream);

    return m.last - i + 1;
}

#endif // GGML_CUDA_BASALT

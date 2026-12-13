// Glue (round K1 of the Basalt port): a routed-expert FFN at decode widths, ggml's MUL_MAT_ID (gate) + MUL_MAT_ID (up)
// + GLU + MUL_MAT_ID (down), on Basalt's grouped expert kernel native_expert_grouped. Written for the fork; the
// kernels are Basalt's shared layer, unchanged (basalt/src/kernels/cuda/iq_kernels.cu, target ggml-basalt-kernels;
// src/basalt/PORTED.md). The plan kernel (basalt-plan.cuh) is glue: it groups the (token, slot) pairs by expert as Basalt's
// moe_plan does (expert_plan.cu), for any number of experts (moe_plan takes at most 256; a MoE cache bank has more
// slots).

#include "basalt-experts.cuh"
#include "basalt-wgemm.cuh"

#if !defined(GGML_CUDA_BASALT)

int ggml_cuda_basalt_try_experts(ggml_backend_cuda_context &, ggml_cgraph *, int) { return 0; }

#else

#include "basalt-plan.cuh"
#include "basalt/kernels/iq_kernels.hpp"

#include <algorithm>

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
// the fork's types in basalt/glue/fork_fmts.cuh, by the same ids
static_assert(GGML_TYPE_Q4_0 == 2 && GGML_TYPE_Q4_1 == 3 && GGML_TYPE_Q1_0 == 41 && GGML_TYPE_PQ2_0 == 142 &&
              GGML_TYPE_PTQ1_0 == 143 && GGML_TYPE_PQ1_0 == 144,
              "fork_fmts.cuh type ids");

static bool basalt_expert_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ1_M:
        case GGML_TYPE_MXFP4: case GGML_TYPE_NVFP4: case GGML_TYPE_Q2_0:
        // the fork's own block types, formats beside Basalt's (basalt/glue/fork_fmts.cuh)
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q1_0: case GGML_TYPE_PQ1_0: case GGML_TYPE_PQ2_0:
        case GGML_TYPE_PTQ1_0:
            return true;
        default:
            return false;
    }
}

namespace {

struct basalt_experts_match {
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up   = nullptr;
    const ggml_tensor * glu  = nullptr;
    ggml_tensor       * down = nullptr;
    int last = -1; // index of the down product's node
    bool merged = false; // gate and up rows from one merged gate_up tensor (gate == up, the gate-up product)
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

// a merged gate_up product's two halves as the GLU reads them: views of `gu` at 0 (gate) and n_ff floats (up)
static bool basalt_merged_halves(const ggml_tensor * gu, const ggml_tensor * glu) {
    const ggml_tensor * g = glu->src[0], * u = glu->src[1];
    const int64_t n_ff = gu->ne[0]/2;
    if (u == nullptr || g->op != GGML_OP_VIEW || u->op != GGML_OP_VIEW || g->src[0] != gu || u->src[0] != gu ||
            gu->type != GGML_TYPE_F32 || !ggml_is_contiguous(gu) || gu->ne[0] != 2*n_ff) {
        return false;
    }
    for (const ggml_tensor * v : { g, u }) {
        if (v->ne[0] != n_ff || v->ne[1] != gu->ne[1] || v->ne[2] != gu->ne[2] || v->ne[3] != 1 ||
                v->nb[1] != gu->nb[1] || v->nb[2] != gu->nb[2]) {
            return false;
        }
    }
    return g->view_offs == 0 && u->view_offs == (size_t) n_ff*sizeof(float);
}

// nothing outside the nodes [i, last] reads a result inside them, and none of them is a graph output: the views between
// the products are in the range, so this is counted here rather than with ggml_can_fuse_subgraph_ext
static bool basalt_range_private(const ggml_cgraph * cgraph, int i, int last) {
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
    return true;
}

static bool basalt_experts_find(const ggml_cgraph * cgraph, int i, int cc, basalt_experts_match & m) {
    // the next computing nodes after i, with only views between them: gate, up, GLU, down; or, for a merged gate_up
    // tensor (fork addition: the gate rows then the up rows of each expert, Basalt's blob order), gate-up, GLU, down
    int idx[4] = { i, -1, -1, -1 };
    int n = 1;
    for (int j = i + 1; j < cgraph->n_nodes && n < 4; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (basalt_is_view_or_noop(t)) {
            continue;
        }
        idx[n++] = j;
    }
    if (n < 3) {
        return false;
    }
    const bool merged = cgraph->nodes[idx[1]]->op == GGML_OP_GLU;
    const int  nn     = merged ? 3 : 4;
    if (n < nn) {
        return false;
    }
    const ggml_tensor * a    = cgraph->nodes[idx[0]];
    const ggml_tensor * b    = merged ? a : cgraph->nodes[idx[1]];
    const ggml_tensor * glu  = cgraph->nodes[idx[nn - 2]];
    ggml_tensor       * down = cgraph->nodes[idx[nn - 1]];
    if (a->op != GGML_OP_MUL_MAT_ID || b->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU || down->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    // GLU in its split form, not swapped: h = act(gate) * up
    const ggml_glu_op gop = ggml_get_glu_op(glu);
    if ((gop != GGML_GLU_OP_SWIGLU && gop != GGML_GLU_OP_GEGLU) || glu->src[1] == nullptr || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up   = nullptr;
    if (merged) {
        if (!basalt_merged_halves(a, glu)) {
            return false;
        }
        gate = up = a;
    } else {
        gate = glu->src[0] == a ? a : glu->src[0] == b ? b : nullptr;
        up   = glu->src[1] == a ? a : glu->src[1] == b ? b : nullptr;
        if (gate == nullptr || up == nullptr || gate == up) {
            return false;
        }
    }
    if (down->src[1] != glu) {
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
    // a merged NVFP4 gate_up has one weight scale an expert for both halves; Basalt's tail has one each
    if (merged && G->type == GGML_TYPE_NVFP4) {
        return false;
    }
    const int64_t n_embd = G->ne[0], n_ff = merged ? G->ne[1]/2 : G->ne[1], n_e = G->ne[2];
    const int64_t n_used = ids->ne[0], T = ids->ne[1];
    if ((merged ? G->ne[1] != 2*n_ff : !ggml_are_same_shape(G, U)) || D->ne[0] != n_ff || D->ne[1] != n_embd ||
            D->ne[2] != n_e || G->ne[3] != 1 || U->ne[3] != 1 || D->ne[3] != 1) {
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
    // the up rows: a tensor of their own, or the second half of each expert's merged gate_up rows
    const char * g0 = (const char *) G->data;
    const ptrdiff_t up_off = merged ? (ptrdiff_t) (n_ff*G->nb[1]) : (const char *) U->data - g0;
    if (G->nb[1] != L.gu_row || U->nb[1] != L.up_row || D->nb[1] != L.d_row ||
            G->nb[2] != U->nb[2] || G->nb[2] != D->nb[2] || G->nb[2] < L.bytes ||
            up_off != (ptrdiff_t) L.up_off || (const char *) D->data - g0 != (ptrdiff_t) L.down_off) {
        return false;
    }
    if (((uintptr_t) g0 & 15) != 0 || (G->nb[2] & 15) != 0) {
        return false;
    }

    // nothing outside the pattern reads the gate, up or GLU results
    if (merged) {
        if (!basalt_range_private(cgraph, idx[0], idx[2])) {
            return false;
        }
    } else {
        const ggml_op ops[] = { a->op, b->op, GGML_OP_GLU, GGML_OP_MUL_MAT_ID };
        const int outputs[] = { idx[3] };
        if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 4, ops, outputs, 1)) {
            return false;
        }
    }
    GGML_UNUSED(cc);

    m.gate   = gate;
    m.up     = up;
    m.glu    = glu;
    m.down   = down;
    m.last   = idx[nn - 1];
    m.merged = merged;
    m.L      = L;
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
    ggml_cuda_basalt_log_once(m.merged ? "experts-merged" : "experts",
        "native_expert_grouped runs gate %s, up %s, down %s%s, %lld x %lld, %lld slots, %lld tokens",
        ggml_type_name(m.gate->src[0]->type), ggml_type_name(m.up->src[0]->type), ggml_type_name(m.down->src[0]->type),
        m.merged ? " (merged gate_up)" : "", (long long) m.gate->src[0]->ne[0], (long long) m.down->src[0]->ne[0],
        (long long) m.gate->src[0]->ne[2], (long long) m.gate->src[2]->ne[1]);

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

// Glue (rounds K1 and K2 of the Basalt port): a routed-expert FFN, ggml's MUL_MAT_ID (gate) + MUL_MAT_ID (up) + GLU +
// MUL_MAT_ID (down), on Basalt's expert kernels. Written for the fork; the kernels are Basalt's shared layer
// (src/basalt/PORTED.md).
//   decode widths (K1): the grouped expert kernel native_expert_grouped (basalt/src/kernels/cuda/iq_kernels.cu, target
//     ggml-basalt-kernels). The plan kernel (basalt-plan.cuh) is glue: it groups the (token, slot) pairs by expert as
//     Basalt's moe_plan does (expert_plan.cu), for any number of experts (moe_plan takes at most 256; a MoE cache bank
//     has more slots).
//   prompt widths (K2): NVFP4 experts on the FP4 block-scaled tensor cores, Basalt's prompt path for chunks of
//     FP4_MIN_TOKENS tokens or more (basalt/src/prefill/moe_fp4.cu, target ggml-basalt-prefill-fp4): the pairs sorted by
//     expert (moe_sort, expert_plan.cu), the tokens rounded to FP4 once, then per batch of experts the tail-scaled SwiGLU
//     gate/up product into BF16 H, H rounded to FP4 and the down product (run_batch, the TMA kernels), its rows written
//     straight to ggml's (token, slot) rows.
//   in place (fork addition): a bank of more slots than the sort takes, whose ids are get_rows(slot map, experts) (a
//     MoE cache's prefill streaming by default), runs on the two-term product as the map's experts, each expert's blob
//     at its slot (Basalt's Product::blobs, as its prompt path reads experts where its tier keeps them).

#include "basalt-experts.cuh"
#include "basalt-wgemm.cuh"

#if !defined(GGML_CUDA_BASALT)

int ggml_cuda_basalt_try_experts(ggml_backend_cuda_context &, ggml_cgraph *, int) { return 0; }

#else

#include "basalt-plan.cuh"
#include "mmq.cuh"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt-mmq-prompt.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <string>

namespace bk  = basalt::kernels;
namespace fp4 = basalt::prefill::fp4;
namespace mmqp = basalt::prefill::mmq;

// Basalt's prompt path runs the NVFP4 experts on the FP4 kernels from this many tokens a chunk, its int8 MMQ below
// (FP4_MIN_TOKENS, src/models/qwen4exp/prefill/layout.hpp; the int8 products are ggml-cuda's MMQ here)
static constexpr int64_t k_basalt_fp4_min_tokens = 1024;
// moe_sort takes at most this many experts (kMaxExpert, src/kernels/cuda/expert_plan.cu)
static constexpr int64_t k_basalt_sort_max_experts = 512;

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
    bool prompt = false; // a prompt chunk on the FP4 prompt kernels, else a decode window on the grouped kernel
    bool two = false;    // the prompt chunk's activations as two FP4 terms (on by default over an 8-bit request)
    // fork addition (a prompt chunk read in place from a MoE cache's slots): the ids are get_rows(map, experts), map
    // I32 [1, n_experts] each expert's slot in the products' bank; the chunk runs as n_experts experts whose blobs are
    // at their slots (Basalt's Product::blobs), nullptr if the ids are the experts
    const ggml_tensor * map = nullptr;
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
// fork addition: ids that are rows of a slot map for the selected experts, get_rows(map, experts) seen through reshapes
// and views at offset 0, with map I32 [1, n_map] contiguous; the map, or nullptr
static const ggml_tensor * basalt_slot_map_of(const ggml_tensor * ids) {
    const ggml_tensor * t = ids;
    while (t != nullptr && (t->op == GGML_OP_RESHAPE || (t->op == GGML_OP_VIEW && t->view_offs == 0))) {
        t = t->src[0];
    }
    if (t == nullptr || t->op != GGML_OP_GET_ROWS || t->src[0] == nullptr) {
        return nullptr;
    }
    const ggml_tensor * map = t->src[0];
    if (map->type != GGML_TYPE_I32 || map->ne[0] != 1 || map->ne[2] != 1 || map->ne[3] != 1 ||
            map->nb[1] != sizeof(int32_t) || map->data == nullptr) {
        return nullptr;
    }
    return map;
}

// fork addition: expert e's blob at its slot map[e] of the bank (Product::blobs) and the inverse, the expert in each
// slot (-1: none; two experts in one slot read the same blob, so either one serves)
static __global__ void basalt_slot_blobs(const int32_t * map, int n_map, int64_t n_slots, const uint8_t * base,
        uint64_t stride, int32_t * inv, unsigned long long * blobs) {
    const int e = blockIdx.x*blockDim.x + threadIdx.x;
    if (e >= n_map) {
        return;
    }
    const int32_t s = map[e];
    const bool ok = s >= 0 && s < n_slots;
    blobs[e] = ok ? (unsigned long long) (uintptr_t) (base + (uint64_t) s*stride) : 0ull;
    if (ok) {
        inv[s] = e;
    }
}

// fork addition: the pairs' slots as the experts in them
static __global__ void basalt_slot_experts(const int32_t * slots, int64_t n, const int32_t * inv, int32_t * out) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int32_t e = inv[slots[i]];
    if (e < 0) {
        __trap(); // a slot no expert of the map is in: the ids are not the map's rows
    }
    out[i] = e;
}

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

// The prompt path's activations are FP4 (W4A4, Basalt's rule from FP4_MIN_TOKENS on): taken where ggml-cuda's MMQ would
// round this product's activations to 4 bits too (NVFP4 on Blackwell unless the graph or GGML_CUDA_MMQ_PREC asks for
// 8), or, opted in with GGML_CUDA_BASALT_ON=a4prompt, over a request for 8 bits (a .basalt pack's NVFP4 experts ask
// for 8: llama-basalt.cpp)
static bool basalt_prompt_a4(const ggml_tensor * mm, int cc) {
    const ggml_prec p = ggml_prec_get_src(mm, 1);
    if (p != GGML_PREC_UNDEFINED && p != GGML_PREC_Q8 && p != GGML_PREC_Q4) {
        return false; // above 8 bits
    }
    if (ggml_cuda_mmq_prec_src1_supported(p) && ggml_cuda_mmq_get_prec_src1(GGML_TYPE_NVFP4, p, cc) == GGML_PREC_Q4) {
        return true;
    }
    return ggml_cuda_basalt_opt_in(cc, "a4prompt");
}

// The widths Basalt's prompt kernels take on the path run here (fp4::run_batch on its TMA kernels): the token planes'
// widths (quantize_tokens: 512, 2048, 2560 of those tma_fits takes) and the BF16 H rounding's (512; its 640 is not a
// TMA width)
static bool basalt_prompt_widths(int64_t n_embd, int64_t n_ff) {
    return n_ff == 512 && (n_embd == 512 || n_embd == 2048 || n_embd == 2560) && fp4::tma_fits((int) n_embd, (int) n_ff);
}

// On by default: a product whose activations ggml-cuda's MMQ would round to 8 bits (the graph asks for 8, as a .basalt
// pack's NVFP4 experts do, or GGML_CUDA_MMQ_PREC makes it 8) runs on Basalt's FP4 prompt products with each activation
// row as two FP4 terms under its one token scale, its rounding and the rounding of what that leaves (about 8 bits;
// fp4::Product::two, the form Basalt's prompt path takes for its other models' experts, e.g.
// src/models/inkling2/prompt.cpp experts_fp4) at twice the FP4 MMA work. GGML_CUDA_BASALT_OFF=a4x2prompt keeps
// ggml-cuda's MMQ; GGML_CUDA_BASALT_ON=a4prompt takes one FP4 term instead.
static bool basalt_prompt_two(const ggml_tensor * mm, int cc) {
    const ggml_prec p = ggml_prec_get_src(mm, 1);
    if ((p != GGML_PREC_UNDEFINED && p != GGML_PREC_Q8) || !ggml_cuda_mmq_prec_src1_supported(p) ||
            ggml_cuda_mmq_get_prec_src1(GGML_TYPE_NVFP4, p, cc) != GGML_PREC_Q8) {
        return false; // above 8 bits, or 4 bits (the one-term path's)
    }
    return !ggml_cuda_basalt_opt_in(cc, "a4prompt") && ggml_cuda_basalt_on(cc, "a4x2prompt");
}

// The widths the two-term path takes: the token planes' two-term widths (quantize_tokens), H's FP16 two-term widths
// (quantize_f16), both products on the 256-row tiles (w_rows a multiple of 256)
static bool basalt_prompt_two_widths(int64_t n_embd, int64_t n_ff) {
    return (n_ff == 512 || n_ff == 1152 || n_ff == 1536) &&
           (n_embd == 1536 || n_embd == 2048 || n_embd == 2304 || n_embd == 2816);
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

// The chain at node i that every path takes: the next computing nodes after i, with only views between them: gate,
// up, GLU, down; or, for a merged gate_up tensor (fork addition: the gate rows then the up rows of each expert,
// Basalt's blob order), gate-up, GLU, down. SwiGLU or GEGLU in split form, not swapped; one ids tensor and one input
// for the products; x one F32 row a token; the down product's F32 rows contiguous; nothing outside the chain reads a
// result inside it. Fills gate, up, glu, down, last and merged. `skip` names the path in GGML_CUDA_BASALT_LOG lines.
static bool basalt_experts_pattern(const ggml_cgraph * cgraph, int i, bool diag, const char * skip, basalt_experts_match & m) {
#define BASALT_SKIP(why, ...) do {                                                                      \
        if (diag) { ggml_cuda_basalt_log_once((std::string(skip) + " " why).c_str(), __VA_ARGS__); }  \
        return false;                                                                                  \
    } while (0)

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
        BASALT_SKIP("pattern-end", "%s: %d computing nodes after it", cgraph->nodes[i]->name, n - 1);
    }
    const bool merged = cgraph->nodes[idx[1]]->op == GGML_OP_GLU;
    const int  nn     = merged ? 3 : 4;
    if (n < nn) {
        BASALT_SKIP("pattern-end", "%s: %d computing nodes after it", cgraph->nodes[i]->name, n - 1);
    }
    const ggml_tensor * a    = cgraph->nodes[idx[0]];
    const ggml_tensor * b    = merged ? a : cgraph->nodes[idx[1]];
    const ggml_tensor * glu  = cgraph->nodes[idx[nn - 2]];
    ggml_tensor       * down = cgraph->nodes[idx[nn - 1]];
    if (a->op != GGML_OP_MUL_MAT_ID || b->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU || down->op != GGML_OP_MUL_MAT_ID) {
        BASALT_SKIP("pattern-ops", "%s: then %s (%s), %s (%s), %s (%s)", a->name,
            cgraph->nodes[idx[1]]->name, ggml_op_name(cgraph->nodes[idx[1]]->op),
            cgraph->nodes[idx[2]]->name, ggml_op_name(cgraph->nodes[idx[2]]->op),
            n > 3 ? cgraph->nodes[idx[3]]->name : "-", n > 3 ? ggml_op_name(cgraph->nodes[idx[3]]->op) : "-");
    }
    // GLU in its split form, not swapped: h = act(gate) * up
    const ggml_glu_op gop = ggml_get_glu_op(glu);
    if ((gop != GGML_GLU_OP_SWIGLU && gop != GGML_GLU_OP_GEGLU) || glu->src[1] == nullptr || ggml_get_op_params_i32(glu, 1) != 0) {
        BASALT_SKIP("glu", "%s: op %d, split %d", glu->name, (int) gop, glu->src[1] != nullptr);
    }
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up   = nullptr;
    if (merged) {
        if (!basalt_merged_halves(a, glu)) {
            BASALT_SKIP("glu", "%s: not the two halves of %s", glu->name, a->name);
        }
        gate = up = a;
    } else {
        gate = glu->src[0] == a ? a : glu->src[0] == b ? b : nullptr;
        up   = glu->src[1] == a ? a : glu->src[1] == b ? b : nullptr;
        if (gate == nullptr || up == nullptr || gate == up) {
            BASALT_SKIP("glu", "%s: its inputs are not %s and %s", glu->name, a->name, b->name);
        }
    }
    if (down->src[1] != glu) {
        BASALT_SKIP("pattern-down", "%s: reads %s, not %s", down->name, down->src[1]->name, glu->name);
    }
    const ggml_tensor * ids = gate->src[2];
    if (up->src[2] != ids || down->src[2] != ids || gate->src[1] != up->src[1]) {
        BASALT_SKIP("ids", "%s: the products' ids or inputs differ", gate->name);
    }

    const ggml_tensor * G = gate->src[0];
    const ggml_tensor * U = up->src[0];
    const ggml_tensor * D = down->src[0];
    const ggml_tensor * x = gate->src[1];
    const int64_t n_embd = G->ne[0], n_ff = merged ? G->ne[1]/2 : G->ne[1], n_e = G->ne[2];
    const int64_t n_used = ids->ne[0], T = ids->ne[1];
    if ((merged ? G->ne[1] != 2*n_ff : !ggml_are_same_shape(G, U)) || D->ne[0] != n_ff || D->ne[1] != n_embd ||
            D->ne[2] != n_e || G->ne[3] != 1 || U->ne[3] != 1 || D->ne[3] != 1) {
        BASALT_SKIP("shapes", "%s: gate %lld x %lld x %lld, down %lld x %lld x %lld", gate->name, (long long) G->ne[0],
            (long long) G->ne[1], (long long) G->ne[2], (long long) D->ne[0], (long long) D->ne[1], (long long) D->ne[2]);
    }
    // x: one F32 row of n_embd per token, read by every slot (broadcast); ids: I32 [n_used, T]; the output F32 rows
    if (x->type != GGML_TYPE_F32 || x->ne[0] != n_embd || x->ne[1] != 1 || x->ne[2] != T || x->ne[3] != 1 ||
            x->nb[0] != sizeof(float) || x->nb[2] != n_embd*sizeof(float)) {
        BASALT_SKIP("x", "%s: %s %lld x %lld x %lld x %lld, nb %zu %zu %zu", gate->name, ggml_type_name(x->type),
            (long long) x->ne[0], (long long) x->ne[1], (long long) x->ne[2], (long long) x->ne[3], x->nb[0], x->nb[1],
            x->nb[2]);
    }
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            down->type != GGML_TYPE_F32 || !ggml_is_contiguous(down) || down->ne[0] != n_embd ||
            down->ne[1] != n_used || down->ne[2] != T || glu->ne[0] != n_ff) {
        BASALT_SKIP("ids/down", "%s: ids %s nb0 %zu, down %s contiguous %d %lld x %lld x %lld", gate->name,
            ggml_type_name(ids->type), ids->nb[0], ggml_type_name(down->type), (int) ggml_is_contiguous(down),
            (long long) down->ne[0], (long long) down->ne[1], (long long) down->ne[2]);
    }

    // nothing outside the pattern reads the gate, up or GLU results
    if (merged) {
        if (!basalt_range_private(cgraph, idx[0], idx[2])) {
            BASALT_SKIP("private", "%s: a result read outside the pattern", gate->name);
        }
    } else {
        const ggml_op ops[] = { a->op, b->op, GGML_OP_GLU, GGML_OP_MUL_MAT_ID };
        const int outputs[] = { idx[3] };
        if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 4, ops, outputs, 1)) {
            BASALT_SKIP("private", "%s: a result read outside the pattern", gate->name);
        }
    }
#undef BASALT_SKIP
    m.gate   = gate;
    m.up     = up;
    m.glu    = glu;
    m.down   = down;
    m.last   = idx[nn - 1];
    m.merged = merged;
    return true;
}

static bool basalt_experts_find(const ggml_cgraph * cgraph, int i, int cc, basalt_experts_match & m) {
    // GGML_CUDA_BASALT_LOG: why a product of a prompt chunk (FP4_MIN_TOKENS tokens or more) keeps ggml-cuda's path, once
    // per reason (the matcher sees every MUL_MAT_ID: lines for the up and down products' own patterns are expected)
    const ggml_tensor * ids0 = cgraph->nodes[i]->src[2];
    const bool diag = ids0 != nullptr && ids0->ne[1] >= k_basalt_fp4_min_tokens;
    if (!basalt_experts_pattern(cgraph, i, diag, "fp4prompt-skip", m)) {
        return false;
    }
#define BASALT_SKIP(why, ...) do {                                                         \
        if (diag) { ggml_cuda_basalt_log_once("fp4prompt-skip " why, __VA_ARGS__); }  \
        return false;                                                                     \
    } while (0)

    const ggml_tensor * gate = m.gate;
    const ggml_tensor * up   = m.up;
    const ggml_tensor * down = m.down;
    const bool          merged = m.merged;
    const ggml_glu_op   gop  = ggml_get_glu_op(m.glu);
    const ggml_tensor * ids  = gate->src[2];
    const ggml_tensor * G    = gate->src[0];
    const ggml_tensor * U    = up->src[0];
    const ggml_tensor * D    = down->src[0];
    if (!basalt_expert_type(G->type) || !basalt_expert_type(U->type) || !basalt_expert_type(D->type)) {
        BASALT_SKIP("types", "%s: %s, %s, %s", gate->name, ggml_type_name(G->type), ggml_type_name(U->type),
            ggml_type_name(D->type));
    }
    // a merged NVFP4 gate_up has one weight scale an expert for both halves; Basalt's tail has one each
    if (merged && G->type == GGML_TYPE_NVFP4) {
        BASALT_SKIP("types", "%s: a merged NVFP4 gate_up", gate->name);
    }
    const int64_t n_embd = G->ne[0], n_ff = merged ? G->ne[1]/2 : G->ne[1], n_e = G->ne[2];
    const int64_t n_used = ids->ne[0], T = ids->ne[1];
    // a decode window on the grouped kernel, or a prompt chunk of NVFP4 SwiGLU experts on the FP4 prompt kernels
    const bool prompt = T >= k_basalt_fp4_min_tokens;
    if (!prompt && (T < 1 || T > k_basalt_experts_max_tokens || n_used*T > k_basalt_experts_max_pairs)) {
        return false;
    }
    if (!basalt_scale_ok(gate) || !basalt_scale_ok(up) || !basalt_scale_ok(down)) {
        const ggml_tensor * sg = ggml_get_src_scale(gate, 0), * su = ggml_get_src_scale(up, 0), * sd = ggml_get_src_scale(down, 0);
        BASALT_SKIP("scale", "%s: weight scales of %lld, %lld, %lld elements (-1: none), activation scales %d %d %d",
            gate->name, sg ? (long long) ggml_nelements(sg) : -1LL, su ? (long long) ggml_nelements(su) : -1LL,
            sd ? (long long) ggml_nelements(sd) : -1LL, ggml_get_src_scale(gate, 1) != nullptr,
            ggml_get_src_scale(up, 1) != nullptr, ggml_get_src_scale(down, 1) != nullptr);
    }
    if (prompt) {
        if (!ggml_cuda_basalt_on(cc, "fp4prompt")) {
            BASALT_SKIP("off", "%s: GGML_CUDA_BASALT_OFF", gate->name);
        }
        // a bank of more slots than the sort takes: its slots read in place through the slot map (fork addition)
        const ggml_tensor * map = n_e > k_basalt_sort_max_experts ? basalt_slot_map_of(ids) : nullptr;
        if (G->type != GGML_TYPE_NVFP4 || U->type != GGML_TYPE_NVFP4 || D->type != GGML_TYPE_NVFP4 ||
                gop != GGML_GLU_OP_SWIGLU ||
                (n_e > k_basalt_sort_max_experts && (map == nullptr || map->ne[1] > k_basalt_sort_max_experts))) {
            BASALT_SKIP("prompt-types", "%s: %s, %s, %s, glu %d, %lld experts", gate->name, ggml_type_name(G->type),
                ggml_type_name(U->type), ggml_type_name(D->type), (int) gop, (long long) n_e);
        }
        // two FP4 terms where MMQ would round to 8 bits; else one FP4 term where the request allows 4 bits
        m.two = basalt_prompt_two(gate, cc) && basalt_prompt_two(up, cc) && basalt_prompt_two(down, cc);
        if (map != nullptr && !m.two) {
            BASALT_SKIP("in-place", "%s: %lld slots read in place take the two-term product only", gate->name,
                (long long) n_e);
        }
        m.map = map;
        if (m.two) {
            if (!basalt_prompt_two_widths(n_embd, n_ff)) {
                BASALT_SKIP("widths", "%s: %lld x %lld (two terms)", gate->name, (long long) n_embd, (long long) n_ff);
            }
        } else {
            if (!basalt_prompt_widths(n_embd, n_ff)) {
                BASALT_SKIP("widths", "%s: %lld x %lld", gate->name, (long long) n_embd, (long long) n_ff);
            }
            if (!basalt_prompt_a4(gate, cc) || !basalt_prompt_a4(up, cc) || !basalt_prompt_a4(down, cc)) {
                BASALT_SKIP("a8", "%s: activation precision asked %d %d %d (GGML_CUDA_BASALT_ON=a4prompt takes FP4 over "
                    "8 bits; GGML_CUDA_BASALT_OFF=a4x2prompt is set)", gate->name, (int) ggml_prec_get_src(gate, 1),
                    (int) ggml_prec_get_src(up, 1), (int) ggml_prec_get_src(down, 1));
            }
        }
    } else if (!ggml_cuda_basalt_on(cc, "experts") || !basalt_prec_q8(gate) || !basalt_prec_q8(up) || !basalt_prec_q8(down)) {
        return false;
    }
    // the gate's type decides the scale tail (NVFP4); a NVFP4 up or down needs a NVFP4 gate's tail
    if ((U->type == GGML_TYPE_NVFP4 || D->type == GGML_TYPE_NVFP4) && G->type != GGML_TYPE_NVFP4) {
        return false;
    }
    if (!bk::native_expert_supported((int) G->type, (int) D->type, n_embd, n_ff, U->type == G->type ? -1 : (int) U->type)) {
        BASALT_SKIP("native", "%s: native_expert_supported", gate->name);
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
        BASALT_SKIP("layout", "%s (%s of %s): rows %zu/%zu %zu/%zu %zu/%zu, experts %zu %zu %zu (blob %zu), up at %lld/%zu, "
            "down at %lld/%zu", gate->name, ggml_op_name(G->op), G->view_src ? G->view_src->name : G->name,
            G->nb[1], (size_t) L.gu_row, U->nb[1], (size_t) L.up_row, D->nb[1], (size_t) L.d_row, G->nb[2], U->nb[2],
            D->nb[2], (size_t) L.bytes, (long long) up_off, (size_t) L.up_off, (long long) ((const char *) D->data - g0),
            (size_t) L.down_off);
    }
    if (((uintptr_t) g0 & 15) != 0 || (G->nb[2] & 15) != 0) {
        BASALT_SKIP("align", "%s: blob at %llu, %zu apart", gate->name, (unsigned long long) (uintptr_t) g0, G->nb[2]);
    }
    // the prompt kernels' tensor maps start each matrix on 16 bytes (tma::launch exits otherwise)
    if (prompt && (L.down_off % 16 != 0 || L.up_off % 16 != 0)) {
        BASALT_SKIP("align", "%s: up at %zu, down at %zu", gate->name, (size_t) L.up_off, (size_t) L.down_off);
    }

#undef BASALT_SKIP
    m.prompt = prompt;
    m.L      = L;
    return true;
}

// A prompt chunk's NVFP4 experts on Basalt's FP4 prompt kernels, as Basalt's prompt path runs a layer's experts
// (Prefill::Run::Chunk::Experts::fp4_fused, src/models/qwen4exp/prefill/expert_fp4.cpp): the experts are the blobs of
// gate->src[0] (a pack's experts, a MoE cache bank, a stream ring entry), the pairs grouped by moe_sort in place of
// Basalt's own grouping, the down rows written to ggml's (token, slot) rows (Batch::dst_ids) in place of Basalt's combine
static void basalt_experts_prompt(ggml_backend_cuda_context & ctx, const basalt_experts_match & m) {
    const ggml_tensor * G   = m.gate->src[0];
    const ggml_tensor * x   = m.gate->src[1];
    const ggml_tensor * ids = m.gate->src[2];
    const int64_t N  = G->ne[0];
    const int64_t FF = G->ne[1];
    const int     E  = (int) G->ne[2];
    const int     K  = (int) ids->ne[0];
    const int     T  = (int) ids->ne[1];
    const int64_t P  = (int64_t) K*T;
    cudaStream_t stream = ctx.stream();

    // the router's choices as [T][K] rows (moe_sort's input): build_moe_ffn's are a view of each token's full ranking
    const int32_t * idp = (const int32_t *) ids->data;
    ggml_cuda_pool_alloc<int32_t> ids_rows(ctx.pool());
    if (ids->nb[1] != (size_t) K*sizeof(int32_t)) {
        ids_rows.alloc(P);
        CUDA_CHECK(cudaMemcpy2DAsync(ids_rows.get(), K*sizeof(int32_t), ids->data, ids->nb[1], K*sizeof(int32_t), T,
            cudaMemcpyDeviceToDevice, stream));
        idp = ids_rows.get();
    }

    // the pairs sorted by expert: each expert's rows (bounds), each row's token and its (token, slot) output row
    ggml_cuda_pool_alloc<char>    sort_scratch(ctx.pool(), bk::moe_sort_scratch((int) P, E));
    ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(), E + 1);
    ggml_cuda_pool_alloc<int32_t> tok(ctx.pool(), P);
    ggml_cuda_pool_alloc<int32_t> dst(ctx.pool(), P);
    ggml_cuda_pool_alloc<int32_t> row_expert(ctx.pool(), P);
    bk::moe_sort(idp, T, K, E, sort_scratch.get(), bounds.get(), tok.get(), dst.get(), row_expert.get(), stream);
    ggml_cuda_pool_alloc<int32_t> tile_off(ctx.pool(), E + 1);
    ggml_cuda_pool_alloc<int32_t> blk_off(ctx.pool(), E + 1);
    ggml_cuda_pool_alloc<int32_t> blk_gate(ctx.pool(), E + 1);
    fp4::plan_blocks(bounds.get(), E, tile_off.get(), blk_off.get(), stream, blk_gate.get());

    // the tokens rounded to FP4 once (the token planes); H's BF16 rows and FP4 planes, by sorted row
    ggml_cuda_pool_alloc<char>     a4x(ctx.pool(), fp4::token_bytes(T, N));
    ggml_cuda_pool_alloc<float>    gsx(ctx.pool(), T);
    ggml_cuda_pool_alloc<uint16_t> h(ctx.pool(), (size_t) P*FF);
    ggml_cuda_pool_alloc<char>     a4h(ctx.pool(), fp4::a4_bytes(P, FF, E));
    ggml_cuda_pool_alloc<float>    gsh(ctx.pool(), fp4::scale_count(P, E));
    fp4::quantize_tokens((const float *) x->data, T, N, N, a4x.get(), gsx.get(), stream);

    // batches of up to kMaxBatch experts (their blob pointers travel in the kernels' parameters)
    const uint8_t * base = (const uint8_t *) G->data;
    for (int e0 = 0; e0 < E; e0 += fp4::kMaxBatch) {
        fp4::Batch b;
        b.n = std::min(fp4::kMaxBatch, E - e0);
        for (int j = 0; j < b.n; ++j) {
            b.blob[j] = base + (size_t) (e0 + j)*G->nb[2];
        }
        b.bounds     = bounds.get() + e0;
        b.tile_off   = tile_off.get() + e0;
        b.blk_off    = blk_off.get() + e0;
        b.blk_gate   = blk_gate.get() + e0;
        b.ids        = tok.get();
        b.a4x        = a4x.get();
        b.gsx        = gsx.get();
        b.tokens     = T;
        b.total_rows = P;
        b.down_off   = m.L.down_off;
        b.tail_off   = m.L.bytes - 16; // the NVFP4 scale tail {s_gate, s_up, s_down, 0}
        b.h_bf16     = h.get();
        b.a4h        = a4h.get();
        b.gsh        = gsh.get();
        b.dm         = (float *) m.down->data;
        b.dst_ids    = dst.get();
        b.n_embd     = (int) N;
        b.ff         = (int) FF;
        fp4::run_batch(b, stream);
    }
}

// The same chunk with two FP4 terms an activation row (on by default over an 8-bit request), as Basalt's prompt path runs
// a layer's experts that way (src/models/inkling2/prompt.cpp, experts_fp4): the layer's experts in one launch per
// product (Product::base, the blobs nb[2] apart), the tokens rounded once to two terms, the gate/up product as the
// tail-scaled SwiGLU into FP16 rows of H by sorted row, H rounded to two terms per expert tile (quantize_f16), the down
// product written to ggml's (token, slot) rows in FP32 (dst_ids) in place of Basalt's FP16 rows and combine
static void basalt_experts_prompt_two(ggml_backend_cuda_context & ctx, const basalt_experts_match & m) {
    const ggml_tensor * G   = m.gate->src[0];
    const ggml_tensor * x   = m.gate->src[1];
    const ggml_tensor * ids = m.gate->src[2];
    const int64_t N  = G->ne[0];
    const int64_t FF = G->ne[1];
    const int     K  = (int) ids->ne[0];
    const int     T  = (int) ids->ne[1];
    const int64_t P  = (int64_t) K*T;
    cudaStream_t stream = ctx.stream();
    // the experts: the bank's, or, read in place from a MoE cache's slots, the slot map's (fork addition)
    const int     E  = m.map != nullptr ? (int) m.map->ne[1] : (int) G->ne[2];

    const int32_t * idp = (const int32_t *) ids->data;
    ggml_cuda_pool_alloc<int32_t> ids_rows(ctx.pool());
    if (ids->nb[1] != (size_t) K*sizeof(int32_t)) {
        ids_rows.alloc(P);
        CUDA_CHECK(cudaMemcpy2DAsync(ids_rows.get(), K*sizeof(int32_t), ids->data, ids->nb[1], K*sizeof(int32_t), T,
            cudaMemcpyDeviceToDevice, stream));
        idp = ids_rows.get();
    }

    // in place (fork addition): each expert's blob at its slot, and the pairs' slots as their experts
    ggml_cuda_pool_alloc<unsigned long long> blobs(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> slot_expert(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> pair_expert(ctx.pool());
    if (m.map != nullptr) {
        blobs.alloc(E);
        slot_expert.alloc(G->ne[2]);
        pair_expert.alloc(P);
        CUDA_CHECK(cudaMemsetAsync(slot_expert.get(), 0xff, G->ne[2]*sizeof(int32_t), stream));
        basalt_slot_blobs<<<(E + 255)/256, 256, 0, stream>>>((const int32_t *) m.map->data, E, G->ne[2],
            (const uint8_t *) G->data, (uint64_t) G->nb[2], slot_expert.get(), blobs.get());
        CUDA_CHECK(cudaGetLastError());
        basalt_slot_experts<<<(unsigned) ((P + 255)/256), 256, 0, stream>>>(idp, P, slot_expert.get(), pair_expert.get());
        CUDA_CHECK(cudaGetLastError());
        idp = pair_expert.get();
    }

    ggml_cuda_pool_alloc<char>    sort_scratch(ctx.pool(), bk::moe_sort_scratch((int) P, E));
    ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(), E + 1);
    ggml_cuda_pool_alloc<int32_t> tok(ctx.pool(), P);
    ggml_cuda_pool_alloc<int32_t> dst(ctx.pool(), P);
    ggml_cuda_pool_alloc<int32_t> row_expert(ctx.pool(), P);
    bk::moe_sort(idp, T, K, E, sort_scratch.get(), bounds.get(), tok.get(), dst.get(), row_expert.get(), stream);
    ggml_cuda_pool_alloc<int32_t> tile_off(ctx.pool(), E + 1);
    ggml_cuda_pool_alloc<int32_t> blk_off(ctx.pool(), E + 1);
    fp4::plan_blocks(bounds.get(), E, tile_off.get(), blk_off.get(), stream);

    // the token planes of two terms (2 * N values a row), H in FP16 by sorted row, H's planes of two terms
    ggml_cuda_pool_alloc<char>     a4x(ctx.pool(), fp4::token_bytes(T, 2*N));
    ggml_cuda_pool_alloc<float>    gsx(ctx.pool(), T);
    ggml_cuda_pool_alloc<uint16_t> h16(ctx.pool(), (size_t) P*FF);
    ggml_cuda_pool_alloc<char>     a4h(ctx.pool(), fp4::a4_bytes(P, 2*FF, E));
    ggml_cuda_pool_alloc<float>    gsh(ctx.pool(), fp4::scale_count(P, E));
    fp4::quantize_tokens((const float *) x->data, T, N, N, a4x.get(), gsx.get(), stream, true);

    fp4::Product gu;
    gu.base     = (const uint8_t *) G->data;
    gu.stride   = G->nb[2];
    gu.blobs    = m.map != nullptr ? blobs.get() : nullptr;
    gu.blk_off  = blk_off.get();
    gu.blocks   = fp4::max_blocks(P, E);
    gu.n        = E;
    gu.w_rows   = 2*FF;
    gu.w_cols   = N;
    gu.a4       = a4x.get();
    gu.gs       = gsx.get();
    gu.bounds   = bounds.get();
    gu.ids      = tok.get();
    gu.tokens   = T;
    gu.swiglu   = true;
    gu.tail_off = m.L.bytes - 16; // the NVFP4 scale tail {s_gate, s_up, s_down, 0}
    gu.dst_f16  = h16.get();
    gu.ld_dst   = FF;
    gu.two      = true;
    fp4::run(gu, stream);

    fp4::quantize_f16(h16.get(), bounds.get(), tile_off.get(), E, a4h.get(), gsh.get(), FF, FF, P, stream);

    fp4::Product d = gu;
    d.swiglu   = false;
    d.ids      = nullptr;
    d.w_off    = m.L.down_off;
    d.w_rows   = N;
    d.w_cols   = FF;
    d.a4       = a4h.get();
    d.gs       = gsh.get();
    d.tile_off = tile_off.get();
    d.dst_f16  = nullptr;
    d.dst      = (float *) m.down->data;
    d.dst_ids  = dst.get();
    d.ld_dst   = N;
    fp4::run(d, stream);
}

// ---- prompt chunks on Basalt's MMQ with 8-bit activations (GGML_CUDA_BASALT_ON=mmqprompt; design c) ----

namespace {

struct basalt_mmqp_match {
    basalt_experts_match m;
    basalt_mmqp_layout   L;
    const ggml_tensor *  scale[3] = { nullptr, nullptr, nullptr }; // gate, up, down (a merged gate_up's for both halves)
    int64_t              piece = 0;  // tokens of each piece of the walk (basalt_mmqp_piece_tokens)
};

}

// The walk's pool cap in bytes: GGML_CUDA_BASALT_MMQP_MIB (0: none), else k_basalt_mmqp_pool_cap_default
static size_t basalt_mmqp_pool_cap() {
    static const size_t cap = [] {
        const char * e = getenv("GGML_CUDA_BASALT_MMQP_MIB");
        return e ? (size_t) strtoull(e, nullptr, 10) << 20 : k_basalt_mmqp_pool_cap_default;
    }();
    return cap;
}

// ggml-cuda's MMQ would round this product's activations to 8 bits (q8_1): the products the walk takes over
static bool basalt_mmqp_act_q8(const ggml_tensor * mm, int cc) {
    const ggml_prec p = ggml_prec_get_src(mm, 1);
    return ggml_cuda_mmq_prec_src1_supported(p) && ggml_cuda_mmq_get_prec_src1(mm->src[0]->type, p, cc) == GGML_PREC_Q8;
}

static bool basalt_mmqp_scale_of(const ggml_tensor * mm, int64_t n_e) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return basalt_mmqp_scale_ok(s != nullptr, s && s->type == GGML_TYPE_F32, s && ggml_is_contiguous(s),
        s ? ggml_nelements(s) : 0, n_e, ggml_get_src_scale(mm, 1) != nullptr);
}

static bool basalt_mmqp_find(const ggml_cgraph * cgraph, int i, int cc, basalt_mmqp_match & q) {
    const ggml_tensor * ids0 = cgraph->nodes[i]->src[2];
    const bool diag = ids0 != nullptr && ids0->ne[1] >= k_basalt_mmqp_min_tokens;
    basalt_experts_match & m = q.m;
    if (!basalt_experts_pattern(cgraph, i, diag, "mmqprompt-skip", m)) {
        return false;
    }
    const ggml_tensor * G = m.gate->src[0];
    const ggml_tensor * U = m.up->src[0];
    const ggml_tensor * D = m.down->src[0];
    const int64_t n_embd = G->ne[0], n_ff = m.merged ? G->ne[1]/2 : G->ne[1], n_e = G->ne[2];

    // where the three matrices are (checked against the tensors' row and expert strides below)
    basalt_mmqp_layout & L = q.L;
    L.type_g   = G->type;
    L.type_u   = U->type;
    L.type_d   = D->type;
    L.n_embd   = n_embd;
    L.n_ff     = n_ff;
    L.merged   = m.merged;
    L.up_off   = m.merged ? (int64_t) (n_ff*G->nb[1]) : (int64_t) ((const char *) U->data - (const char *) G->data);
    L.down_off = (int64_t) ((const char *) D->data - (const char *) G->data);
    L.g_stride = (int64_t) G->nb[2];
    L.u_stride = (int64_t) U->nb[2];
    L.d_stride = (int64_t) D->nb[2];

    basalt_mmqp_req r;
    r.opt_in    = true; // the caller asked ggml_cuda_basalt_opt_in(cc, "mmqprompt")
    r.tokens    = m.gate->src[2]->ne[1];
    r.n_expert  = n_e;
    r.swiglu    = ggml_get_glu_op(m.glu) == GGML_GLU_OP_SWIGLU;
    r.act_q8    = basalt_mmqp_act_q8(m.gate, cc) && basalt_mmqp_act_q8(m.up, cc) && basalt_mmqp_act_q8(m.down, cc);
    r.type_g    = G->type;
    r.type_u    = U->type;
    r.type_d    = D->type;
    r.scales_ok = basalt_mmqp_scale_of(m.gate, n_e) && basalt_mmqp_scale_of(m.up, n_e) && basalt_mmqp_scale_of(m.down, n_e);
    if (basalt_mmqp_type(G->type) && basalt_mmqp_type(U->type) && basalt_mmqp_type(D->type)) {
        // mmq::fits takes only the types Basalt's MMQ covers, and says once when a card has no tile; asked for each
        // product the plan runs, with its rows
        r.fits      = basalt_mmqp_plan_fits(L, [](int type, int64_t rows) { return mmqp::fits(type, rows); });
        r.read_past = mmqp::read_past_bytes((int) G->type, n_embd) + mmqp::read_past_bytes((int) U->type, n_embd) +
                      mmqp::read_past_bytes((int) D->type, n_ff);
    }
    {
        const int64_t K = m.gate->src[2]->ne[0];
        r.piece = basalt_mmqp_piece_tokens(r.tokens, basalt_mmqp_pool_cap(), [&](int64_t t) {
            const int64_t P = K*t;
            return basalt_mmqp_pool_bytes(P, n_ff, n_e, mmqp::q8_bytes(P, n_embd), mmqp::q8_bytes(P, n_ff),
                bk::moe_sort_scratch((int) P, (int) n_e));
        });
    }
    q.piece = r.piece;
    const basalt_mmqp_why why = basalt_mmqp_choose(r);
    if (why != BASALT_MMQP_OK) {
        if (diag) {
            ggml_cuda_basalt_log_once((std::string("mmqprompt-skip ") + basalt_mmqp_why_name(why)).c_str(),
                "%s: %s, %s, %s, %lld experts, %lld tokens, activations asked %d %d %d", m.gate->name,
                ggml_type_name(G->type), ggml_type_name(U->type), ggml_type_name(D->type), (long long) n_e,
                (long long) r.tokens, (int) ggml_prec_get_src(m.gate, 1), (int) ggml_prec_get_src(m.up, 1),
                (int) ggml_prec_get_src(m.down, 1));
        }
        return false;
    }
    // the weights read in place: contiguous rows, whole blocks from one expert to the next (mmq_args counts the expert
    // stride in blocks)
    const size_t rg = ggml_row_size(G->type, n_embd), ru = ggml_row_size(U->type, n_embd), rd = ggml_row_size(D->type, n_ff);
    if (G->nb[1] != rg || U->nb[1] != ru || D->nb[1] != rd ||
            G->nb[2] % ggml_type_size(G->type) != 0 || U->nb[2] % ggml_type_size(U->type) != 0 ||
            D->nb[2] % ggml_type_size(D->type) != 0 ||
            G->nb[2] < (size_t) G->ne[1]*rg || U->nb[2] < (size_t) n_ff*ru || D->nb[2] < (size_t) n_embd*rd) {
        if (diag) {
            ggml_cuda_basalt_log_once("mmqprompt-skip layout", "%s: rows %zu/%zu %zu/%zu %zu/%zu, experts %zu %zu %zu apart",
                m.gate->name, G->nb[1], rg, U->nb[1], ru, D->nb[1], rd, G->nb[2], U->nb[2], D->nb[2]);
        }
        return false;
    }
    q.scale[0] = ggml_get_src_scale(m.gate, 0);
    q.scale[1] = m.merged ? q.scale[0] : ggml_get_src_scale(m.up, 0);
    q.scale[2] = ggml_get_src_scale(m.down, 0);
    return true;
}

// {s_gate, s_up, s_down, 0} per expert from the products' scale tensors (basalt_mmqp_tail_of)
static __global__ void basalt_mmqp_tails_kernel(const float * sg, int64_t ng, const float * su, int64_t nu,
        const float * sd, int64_t nd, int64_t n_e, float4 * tails) {
    const int64_t e = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (e < n_e) {
        const basalt_mmqp_tail t = basalt_mmqp_tail_of(e, sg, ng, su, nu, sd, nd);
        tails[e] = make_float4(t.g, t.u, t.d, t.z);
    }
}

// Basalt's MMQ launch context (llama.cpp's MMQ keeps a small scratch pool for its stream-k fixup), one per device
static mmqp::Context & basalt_mmqp_context(int device) {
    static std::mutex mtx;
    static std::unique_ptr<mmqp::Context> ctxs[GGML_CUDA_MAX_DEVICES];
    std::lock_guard<std::mutex> lock(mtx);
    if (!ctxs[device]) {
        ggml_cuda_set_device(device);
        ctxs[device].reset(new mmqp::Context());
    }
    return *ctxs[device];
}

// A prompt chunk's experts as Basalt's MMQ walk runs a group (compute_mmq, src/models/qwen4exp/prefill/expert_mmq.cpp),
// over every expert at once: the pairs sorted by expert (moe_sort), the activations as q8_1 rows in that order
// (mmq::quantize through the rows' tokens), the gate/up product(s), the tail-scaled SwiGLU (mmq::swiglu, each row's
// expert given), H as q8_1 rows, the down product into ggml's (token, slot) rows. The grid covers T rows an expert (no
// expert takes a token twice), as ggml-cuda's MMQ does for MUL_MAT_ID. The walk runs in pieces of q.piece tokens
// (basalt_mmqp_piece_tokens: the whole chunk unless its pool buffers would pass the cap), each the same walk on its
// own tokens: x row t and down rows t*K .. t*K+K-1 belong to token t alone.
static void basalt_experts_mmq(ggml_backend_cuda_context & ctx, const basalt_mmqp_match & q) {
    const basalt_experts_match & m = q.m;
    const ggml_tensor * G   = m.gate->src[0];
    const ggml_tensor * x   = m.gate->src[1];
    const ggml_tensor * ids = m.gate->src[2];
    const int64_t N  = q.L.n_embd;
    const int64_t FF = q.L.n_ff;
    const int     E  = (int) G->ne[2];
    const int     K  = (int) ids->ne[0];
    const int     T  = (int) ids->ne[1];
    const int     TP = (int) std::min<int64_t>(q.piece, T);
    cudaStream_t stream = ctx.stream();
    mmqp::Context & mctx = basalt_mmqp_context(ctx.device);

    // the experts' scale tails {s_gate, s_up, s_down, 0}, once for every piece
    ggml_cuda_pool_alloc<float> tails(ctx.pool());
    const float * tail = nullptr;
    if (q.scale[0] || q.scale[1] || q.scale[2]) {
        tails.alloc((size_t) 4*E);
        const float * s[3];
        int64_t       n[3];
        for (int j = 0; j < 3; ++j) {
            s[j] = q.scale[j] ? (const float *) q.scale[j]->data : nullptr;
            n[j] = q.scale[j] ? ggml_nelements(q.scale[j]) : 0;
        }
        basalt_mmqp_tails_kernel<<<(E + 255)/256, 256, 0, stream>>>(s[0], n[0], s[1], n[1], s[2], n[2], E,
            (float4 *) tails.get());
        CUDA_CHECK(cudaGetLastError());
        tail = tails.get();
    }

    basalt_mmqp_product prod[3];
    const int n_prod = basalt_mmqp_plan(q.L, prod);
    const char * w0 = (const char *) G->data;

    for (int t0 = 0; t0 < T; t0 += TP) {
        const int     Tt = std::min(TP, T - t0);
        const int64_t P  = (int64_t) K*Tt;

        // the piece's router choices as [Tt][K] rows (moe_sort's input)
        const int32_t * idp = (const int32_t *) ((const char *) ids->data + (size_t) t0*ids->nb[1]);
        ggml_cuda_pool_alloc<int32_t> ids_rows(ctx.pool());
        if (ids->nb[1] != (size_t) K*sizeof(int32_t)) {
            ids_rows.alloc(P);
            CUDA_CHECK(cudaMemcpy2DAsync(ids_rows.get(), K*sizeof(int32_t), idp, ids->nb[1], K*sizeof(int32_t), Tt,
                cudaMemcpyDeviceToDevice, stream));
            idp = ids_rows.get();
        }
        ggml_cuda_pool_alloc<char>    sort_scratch(ctx.pool(), bk::moe_sort_scratch((int) P, E));
        ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(), E + 1);
        ggml_cuda_pool_alloc<int32_t> tok(ctx.pool(), P);
        ggml_cuda_pool_alloc<int32_t> dst(ctx.pool(), P);
        ggml_cuda_pool_alloc<int32_t> row_expert(ctx.pool(), P);
        bk::moe_sort(idp, Tt, K, E, sort_scratch.get(), bounds.get(), tok.get(), dst.get(), row_expert.get(), stream);

        // the piece's activations as q8_1 rows in expert order, for the gate's type (Basalt's prepare_products)
        ggml_cuda_pool_alloc<char> xq(ctx.pool(), mmqp::q8_bytes(P, N));
        mmqp::quantize((const float *) x->data + (size_t) t0*N, tok.get(), xq.get(), (int) q.L.type_g, N, N, P, stream);
        ggml_cuda_pool_alloc<int32_t> ident(ctx.pool(), P);
        mmqp::iota(ident.get(), P, stream);

        ggml_cuda_pool_alloc<float> gu(ctx.pool(), (size_t) P*2*FF);
        ggml_cuda_pool_alloc<char>  hq(ctx.pool(), mmqp::q8_bytes(P, FF));
        float * down_rows = (float *) m.down->data + (size_t) t0*K*N;
        for (int k = 0; k < n_prod; ++k) {
            const basalt_mmqp_product & b = prod[k];
            if (b.from_h) {
                // the tail-scaled SwiGLU over the GU rows, then H as q8_1 rows for the down product's type
                ggml_cuda_pool_alloc<float> h(ctx.pool(), (size_t) P*FF);
                mmqp::SwigluForm form;
                form.row_expert = row_expert.get();
                mmqp::swiglu(gu.get(), h.get(), P, FF, false, stream, tail, bounds.get(), E, form);
                mmqp::quantize(h.get(), nullptr, hq.get(), (int) q.L.type_d, FF, FF, P, stream);
            }
            mmqp::Product pr;
            pr.w            = w0 + b.w_off;
            pr.type         = (int) b.type;
            pr.w_rows       = b.w_rows;
            pr.w_cols       = b.w_cols;
            pr.expert_bytes = (size_t) b.expert_bytes;
            pr.n            = E;
            pr.xq           = b.from_h ? (const void *) hq.get() : (const void *) xq.get();
            pr.bounds       = bounds.get();
            pr.ids          = b.from_h ? dst.get() : ident.get();
            pr.total_rows   = P;
            pr.max_rows     = Tt;
            pr.dst          = b.from_h ? down_rows : gu.get() + b.dst_col;
            pr.ld_dst       = b.ld_dst;
            mctx.run(pr, stream);
        }
    }
}

int ggml_cuda_basalt_try_experts(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    // the device and GGML_CUDA_BASALT_OFF=all here; each path's own switch in basalt_experts_find
    if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID || !ggml_cuda_basalt_on(cc, "all")) {
        return 0;
    }
    basalt_experts_match m;
    if (!basalt_experts_find(cgraph, i, cc, m)) {
        // a prompt chunk the paths above leave to ggml-cuda: Basalt's MMQ walk, opted in
        basalt_mmqp_match q;
        if (!ggml_cuda_basalt_opt_in(cc, "mmqprompt") || !basalt_mmqp_find(cgraph, i, cc, q)) {
            return 0;
        }
        ggml_cuda_basalt_log_once("mmqprompt",
            "Basalt's MMQ walk runs gate %s, up %s, down %s%s with 8-bit activations, %lld x %lld, %lld experts, %lld tokens",
            ggml_type_name(q.L.type_g), ggml_type_name(q.L.type_u), ggml_type_name(q.L.type_d),
            q.m.merged ? " (merged gate_up)" : "", (long long) q.L.n_embd, (long long) q.L.n_ff,
            (long long) q.m.gate->src[0]->ne[2], (long long) q.m.gate->src[2]->ne[1]);
        basalt_experts_mmq(ctx, q);
        return q.m.last - i + 1;
    }
    if (m.prompt && m.two && m.map != nullptr) {
        ggml_cuda_basalt_log_once("a4x2prompt-in-place",
            "moe_fp4 reads the NVFP4 experts in place from %lld slots of a bank through the slot map of %lld experts, "
            "%lld tokens", (long long) m.gate->src[0]->ne[2], (long long) m.map->ne[1], (long long) m.gate->src[2]->ne[1]);
    }
    if (m.prompt && m.two) {
        ggml_cuda_basalt_log_once("a4x2prompt",
            "moe_fp4 runs the NVFP4 experts with two FP4 terms an activation row over the graph's 8-bit request "
            "(GGML_CUDA_BASALT_OFF=a4x2prompt keeps MMQ), %lld x %lld, %lld experts, %lld tokens",
            (long long) m.gate->src[0]->ne[0], (long long) m.down->src[0]->ne[0], (long long) m.gate->src[0]->ne[2],
            (long long) m.gate->src[2]->ne[1]);
        basalt_experts_prompt_two(ctx, m);
        return m.last - i + 1;
    }
    if (m.prompt) {
        ggml_cuda_basalt_log_once("fp4prompt",
            "moe_fp4 run_batch (TMA) runs the NVFP4 experts with FP4 activations%s, %lld x %lld, %lld experts, %lld tokens",
            ggml_prec_get_src(m.gate, 1) == GGML_PREC_Q8 ? " over the graph's 8-bit request (GGML_CUDA_BASALT_ON=a4prompt)" : "",
            (long long) m.gate->src[0]->ne[0], (long long) m.down->src[0]->ne[0], (long long) m.gate->src[0]->ne[2],
            (long long) m.gate->src[2]->ne[1]);
        basalt_experts_prompt(ctx, m);
        return m.last - i + 1;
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

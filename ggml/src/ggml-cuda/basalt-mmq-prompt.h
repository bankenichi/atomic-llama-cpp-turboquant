#pragma once

// The routed experts of a prompt chunk on Basalt's MMQ (glue, Basalt port round K, design c): the decision, the product
// plan and the per-expert scales of the walk in basalt-experts.cu, opted in with GGML_CUDA_BASALT_ON=mmqprompt.
// CUDA-free apart from the scale helper's qualifiers, so tests/test-basalt-mmq-prompt.cpp checks it on the CPU.
//
// The walk is Basalt's MMQ expert walk (Prefill::Run::Chunk::Experts::Group::compute_mmq,
// src/models/qwen4exp/prefill/expert_mmq.cpp, read in place): the activations as q8_1 rows in expert order, the gate and
// up products on Basalt's MMQ (src/prefill/mmq/, its NVFP4 instance among them), the tail-scaled SwiGLU, H as q8_1 rows,
// the down product. Basalt runs it in groups of up to 16 experts whose row counts the host knows; here the router's
// choices are on the device, so the walk takes every expert in one launch per product, with the bounds moe_sort writes
// (as ggml-cuda's own MMQ does for MUL_MAT_ID), and the down rows go straight to ggml's (token, slot) rows.
// Written by an AI agent (Claude Opus 5.5).

#include "ggml.h"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define BASALT_MMQP_HD __host__ __device__
#else
#define BASALT_MMQP_HD
#endif

// above the decode window: up to 16 tokens are Basalt's grouped expert kernel's (k_basalt_experts_max_tokens)
static constexpr int64_t k_basalt_mmqp_min_tokens = 17;
// moe_sort takes at most this many experts (kMaxExpert, basalt/src/kernels/cuda/expert_plan.cu)
static constexpr int64_t k_basalt_mmqp_max_experts = 512;

// What the glue found about one gate, up, GLU, down chain (basalt_experts_pattern matched it).
struct basalt_mmqp_req {
    bool      opt_in    = false;  // GGML_CUDA_BASALT_ON=mmqprompt, not turned off, a device Basalt's targets are built for
    int64_t   tokens    = 0;
    int64_t   n_expert  = 0;
    bool      swiglu    = false;  // SwiGLU (Basalt's MMQ walk has no GEGLU)
    bool      act_q8    = false;  // ggml-cuda's MMQ would round every product's activations to 8 bits (q8_1)
    ggml_type type_g    = GGML_TYPE_COUNT;
    ggml_type type_u    = GGML_TYPE_COUNT;
    ggml_type type_d    = GGML_TYPE_COUNT;
    bool      fits      = false;  // Basalt's mmq::fits for each product's type and rows
    size_t    read_past = 0;      // mmq::read_past_bytes of the three matrices, summed (read in place: must be 0)
    bool      scales_ok = false;  // basalt_mmqp_scale_ok for the three products
};

enum basalt_mmqp_why {
    BASALT_MMQP_OK = 0,
    BASALT_MMQP_OFF,        // not opted in
    BASALT_MMQP_TOKENS,     // a decode window
    BASALT_MMQP_EXPERTS,    // more experts than moe_sort takes
    BASALT_MMQP_GLU,        // not SwiGLU
    BASALT_MMQP_ACT,        // ggml-cuda would not take 8-bit activations here (4 bits, or above 8)
    BASALT_MMQP_TYPES,      // a type outside NVFP4 / MXFP4, or gate and up of two types
    BASALT_MMQP_FITS,       // Basalt's MMQ has no tile for a product on this card
    BASALT_MMQP_READ_PAST,  // a matrix would be read past its last row
    BASALT_MMQP_SCALES,     // a weight scale of another form, or an activation scale
};

inline const char * basalt_mmqp_why_name(basalt_mmqp_why w) {
    switch (w) {
        case BASALT_MMQP_OK:        return "ok";
        case BASALT_MMQP_OFF:       return "off";
        case BASALT_MMQP_TOKENS:    return "tokens";
        case BASALT_MMQP_EXPERTS:   return "experts";
        case BASALT_MMQP_GLU:       return "glu";
        case BASALT_MMQP_ACT:       return "act";
        case BASALT_MMQP_TYPES:     return "types";
        case BASALT_MMQP_FITS:      return "fits";
        case BASALT_MMQP_READ_PAST: return "read-past";
        case BASALT_MMQP_SCALES:    return "scales";
    }
    return "?";
}

// The weight types the walk takes: the FP4 expert formats of design c (Basalt's MMQ has an instance for each).
inline bool basalt_mmqp_type(ggml_type t) {
    return t == GGML_TYPE_NVFP4 || t == GGML_TYPE_MXFP4;
}

inline basalt_mmqp_why basalt_mmqp_choose(const basalt_mmqp_req & r) {
    if (!r.opt_in) {
        return BASALT_MMQP_OFF;
    }
    if (r.tokens < k_basalt_mmqp_min_tokens) {
        return BASALT_MMQP_TOKENS;
    }
    if (r.n_expert < 1 || r.n_expert > k_basalt_mmqp_max_experts) {
        return BASALT_MMQP_EXPERTS;
    }
    if (!r.swiglu) {
        return BASALT_MMQP_GLU;
    }
    if (!r.act_q8) {
        return BASALT_MMQP_ACT;
    }
    // one q8_1 copy of the activations serves the gate and the up product, so they share a type (as in Basalt's walk,
    // which rounds them for the gate's type)
    if (!basalt_mmqp_type(r.type_g) || !basalt_mmqp_type(r.type_d) || r.type_u != r.type_g) {
        return BASALT_MMQP_TYPES;
    }
    if (!r.fits) {
        return BASALT_MMQP_FITS;
    }
    if (r.read_past != 0) {
        return BASALT_MMQP_READ_PAST;
    }
    if (!r.scales_ok) {
        return BASALT_MMQP_SCALES;
    }
    return BASALT_MMQP_OK;
}

// One product's weight scale as the graph gives it (ggml_get_src_scale(mm, 0)): none, or F32, contiguous, one value an
// expert or one for all; and no activation scale (ggml_get_src_scale(mm, 1)), which the walk does not apply.
inline bool basalt_mmqp_scale_ok(bool has_w_scale, bool f32, bool contiguous, int64_t n, int64_t n_expert, bool has_act_scale) {
    if (has_act_scale) {
        return false;
    }
    return !has_w_scale || (f32 && contiguous && (n == 1 || n == n_expert));
}

// The scales of expert e as the SwiGLU reads them, {s_gate, s_up, s_down, 0} (Basalt's NVFP4 tail form): from each
// product's scale tensor (n values: one an expert, or one for all), 1 where a product has none. The pack's experts carry
// the same values in their blob tails; a GGUF model has only the tensors, so the walk always reads the tensors.
struct basalt_mmqp_tail {
    float g, u, d, z;
};

BASALT_MMQP_HD inline float basalt_mmqp_scale_at(const float * s, int64_t n, int64_t e) {
    return s == nullptr || n <= 0 ? 1.0f : s[n == 1 ? 0 : e];
}

BASALT_MMQP_HD inline basalt_mmqp_tail basalt_mmqp_tail_of(int64_t e, const float * sg, int64_t ng, const float * su,
                                                          int64_t nu, const float * sd, int64_t nd) {
    basalt_mmqp_tail t;
    t.g = basalt_mmqp_scale_at(sg, ng, e);
    t.u = basalt_mmqp_scale_at(su, nu, e);
    t.d = basalt_mmqp_scale_at(sd, nd, e);
    t.z = 0.0f;
    return t;
}

// Where the three matrices are: byte offsets from the gate tensor's data to expert 0's up and down matrices, and the
// bytes from one expert to the next in each tensor. A .basalt pack or a MoE cache bank: one blob an expert (gate rows,
// up rows, down rows; one stride). A merged gate_up tensor: the up rows right after each expert's gate rows. A GGUF
// model: three tensors of their own. Rows are contiguous (each row its ggml row size).
struct basalt_mmqp_layout {
    ggml_type type_g   = GGML_TYPE_COUNT;
    ggml_type type_u   = GGML_TYPE_COUNT;
    ggml_type type_d   = GGML_TYPE_COUNT;
    int64_t   n_embd   = 0;
    int64_t   n_ff     = 0;
    bool      merged   = false;
    int64_t   up_off   = 0;
    int64_t   down_off = 0;
    int64_t   g_stride = 0;
    int64_t   u_stride = 0;
    int64_t   d_stride = 0;
};

// One MMQ launch over every expert (Basalt's mmq::Product, its weights in place).
struct basalt_mmqp_product {
    ggml_type type         = GGML_TYPE_COUNT;
    int64_t   w_off        = 0;  // expert 0's matrix, from the gate tensor's data
    int64_t   w_rows       = 0;
    int64_t   w_cols       = 0;
    int64_t   expert_bytes = 0;
    int64_t   dst_col      = 0;  // the output rows' first column
    int64_t   ld_dst       = 0;  // floats from one output row to the next
    bool      from_h       = false;  // reads the quantized H (the down product), else the quantized activations
};

// The products in launch order: the gate and up rows as one [2 n_ff] matrix when the up rows follow each expert's gate
// rows (the pack's blobs, a merged gate_up), else a gate and an up product into the two halves of the GU rows (Basalt
// does the same when they are not adjacent); then the down product. Returns 2 or 3.
inline int basalt_mmqp_plan(const basalt_mmqp_layout & L, basalt_mmqp_product p[3]) {
    const int64_t gate_bytes = L.n_ff*(int64_t) ggml_row_size(L.type_g, L.n_embd);
    // (both halves inside one expert's stride: a GGUF gate tensor whose experts lie one matrix apart is never one with
    // the up tensor, even where that tensor starts right after the gate's first expert)
    const bool    one_gu     = L.merged ||
        (L.type_u == L.type_g && L.up_off == gate_bytes && L.u_stride == L.g_stride && L.g_stride >= 2*gate_bytes);
    int n = 0;
    if (one_gu) {
        p[n++] = { L.type_g, 0, 2*L.n_ff, L.n_embd, L.g_stride, 0, 2*L.n_ff, false };
    } else {
        p[n++] = { L.type_g, 0, L.n_ff, L.n_embd, L.g_stride, 0, 2*L.n_ff, false };
        p[n++] = { L.type_u, L.up_off, L.n_ff, L.n_embd, L.u_stride, L.n_ff, 2*L.n_ff, false };
    }
    p[n++] = { L.type_d, L.down_off, L.n_embd, L.n_ff, L.d_stride, 0, L.n_embd, true };
    return n;
}

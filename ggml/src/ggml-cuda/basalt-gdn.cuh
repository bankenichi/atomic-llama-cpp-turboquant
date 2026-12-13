#pragma once

// The gated delta-net (GDN) layer of a prompt chunk on Basalt's prompt kernels (basalt/src/kernels/cuda/gdn_prompt.cu,
// gdn_recurrence, a target of Basalt's shared layer), called as Basalt's dense prompt path calls it. The graph chain
//
//     x = CONCAT(hist, TRANSPOSE(qkv))                       CPY(VIEW(x, its last 3 columns), the conv-state cell)
//     c = SILU(SSM_CONV(x, conv_w))
//     q = SCALE(RMS_NORM(VIEW(c, q)), 1/sqrt(S))             k = SCALE(RMS_NORM(VIEW(c, k)), 1/sqrt(S))   (L2 norms)
//     o = GATED_DELTA_NET(q, k, VIEW(c, v), gate, beta, s)   CPY(VIEW(o, its state), the state cell)
//     y = MUL(MUL(RMS_NORM(VIEW(o, its output)), gamma), SIGMOID(z))      (a sigmoid gate: Qwen4)
//       = GLU(SWIGLU, z, MUL(RMS_NORM(VIEW(o, its output)), gamma))      (a SiLU gate: Qwen3.5, Qwen3.6)
//       = MUL(MUL(RMS_NORM(VIEW(o, its output)), gamma), SILU(z))
//
// runs as one call at y: the 4-tap causal conv + SiLU, the q/k L2 norms (rounded to BF16), the recurrence in 16-token
// chunks on the tensor cores with the state in FP32, the conv history, and the closing gated norm into y. Keyed on the
// ops and on the geometry Basalt's kernels take, not on the architecture: state size 128, 16 key heads, 32 or 48 value
// heads, 4 conv taps, F32 activations, one sequence, more than 32 tokens (Basalt's decode window; shorter steps keep
// ggml-cuda's kernels), the gates already activated (no raw gates, replay, rows mode or state snapshots), the
// L2-norm epsilon equal to the closing norm's (Basalt takes one). The conv-state and state CPYs are optional; where
// present they are written at y. Only where Basalt's targets are built (GGML_CUDA_BASALT) and on a device they are
// built for; GGML_CUDA_BASALT_OFF=gdnprompt keeps ggml-cuda's ops.
//
// The call reads qkv, hist, gate, beta and z at y, after ggml-alloc has freed them: graph_optimize keeps them (and the
// GDN node's output, whose buffer holds the state and the recurrence's output in between) allocated until y. Before
// recording a chain the evaluator also checks that no node it runs in between writes those tensors or touches the two
// cells, so a graph that was not optimized (or allocated otherwise) runs the chain only where that holds.

#include "common.cuh"
#include "ggml-backend-impl.h"

// graph_optimize: keeps what each chain reads at y allocated until y (once per split graph, before allocation)
void ggml_cuda_basalt_gdn_add_alloc_deps(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph,
                                         ggml_backend_graph_optimize_params * params);

// At the start of a graph evaluation: forget the chains recorded for the previous one.
void ggml_cuda_basalt_gdn_reset(ggml_backend_cuda_context & ctx);

// At a CONCAT (cgraph->nodes[i]): whether it starts a chain that runs here. The chain is recorded for this
// evaluation, and the CONCAT is done (its work moves to y).
bool ggml_cuda_basalt_gdn_begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// Whether `node` belongs to a recorded chain: y runs the chain, the GATED_DELTA_NET reads the initial state into
// Basalt's layout, the other nodes have nothing to do.
bool ggml_cuda_basalt_gdn_take(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

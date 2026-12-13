#pragma once

// A routed-expert FFN at decode widths on Basalt's grouped expert kernel (basalt/src/kernels/cuda/iq_kernels.cu,
// native_expert_grouped, a target of Basalt's shared layer): the graph pattern
//
//     g = MUL_MAT_ID(gate, x, ids)    u = MUL_MAT_ID(up, x, ids)    h = GLU(g, u)    y = MUL_MAT_ID(down, h, ids)
//
// (SWIGLU or GEGLU, split form; g and u in either order, only views between them) runs as one call when gate, up and
// down are strided views of expert blobs in Basalt's native layout: expert e's gate rows, up rows and down rows one
// after another at gate->data + e*nb[2] (the experts of a .basalt pack, and the MoE cache's blob banks), for a NVFP4
// gate followed by the FP32 scale tail {s_gate, s_up, s_down, 0}. Keyed on the weight types and the layout, not on the
// architecture. Only where Basalt's targets are built (GGML_CUDA_BASALT) and on a device they are built for.
//
// Prompt chunks of 1024 tokens or more (Basalt's FP4_MIN_TOKENS) of NVFP4 SwiGLU experts in the same layout run on
// Basalt's FP4 prompt kernels instead (basalt/src/prefill/moe_fp4.cu, W4A4) where the graph's activation request allows
// 4 bits (GGML_CUDA_BASALT_ON=a4prompt also over an 8-bit request), at the widths those kernels take (n_ff 512; n_embd
// 512, 2048 or 2560) and up to 512 experts. GGML_CUDA_BASALT_OFF=fp4prompt keeps them on ggml-cuda, =experts keeps
// the decode windows there.

#include "common.cuh"

// The number of graph nodes from cgraph->nodes[i] that the pattern consumed (computed into the down product's
// output), or 0 if the nodes there are not the pattern, or the kernel does not take its types, shapes or layout.
int ggml_cuda_basalt_try_experts(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

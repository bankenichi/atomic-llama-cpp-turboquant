#pragma once

// Fork addition on Basalt's frame (round K of the Basalt port, the fork's own weight types): the binary-factor (S1_32)
// routed experts of a decode window, both banks and the activation in one plan, as Basalt's grouped expert kernel does
// for its block types. The graph pattern is llama-factored.h's, per layer:
//
//     gate-up bank:  s = GET_ROWS(s_pre)   x' = MUL(s, x)   z = MUL_MAT_ID(V, x')   y = MUL_MAT_ID(U, z)
//                    o = GET_ROWS(s_post)  gu = MUL(y, o)
//     activation:    h = GLU(view(gu, gate), view(gu, up))   (SwiGLU, split form, not swapped)
//     down bank:     the same four products and two gathers on h
//
// with V and U sign matrices (S1_32) per expert and F16 or F32 scale vectors. Keyed on the types and the pattern, not on
// the architecture. Basalt's frame: the (token, slot) pairs grouped by expert (basalt-plan.cuh), each group's weight
// words decoded once and applied to all of its entries, q8_1 activations as Basalt and ggml-cuda quantize them, one
// launch per product with the groups strided over the grid. The kernels are the fork's (Basalt has no sign-factor
// format); they need no Basalt target and run on any NVIDIA device with dp4a. Off with GGML_CUDA_BASALT_OFF=factor.

#include "common.cuh"

// The number of graph nodes from cgraph->nodes[i] that the pattern consumed (computed into the down bank's output), or
// 0 if the nodes there are not the pattern or the kernels do not take its types or shapes.
int ggml_cuda_basalt_try_factor(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

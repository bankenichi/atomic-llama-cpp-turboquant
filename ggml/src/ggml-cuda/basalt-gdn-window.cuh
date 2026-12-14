#pragma once

// GGML_OP_GDN_COMMIT and GGML_OP_GDN_WINDOW (ggml.h: a gated delta-net layer between its projections, on states in
// Basalt's layout) on Basalt's kernels: the commit is gdn_commit_layers (basalt/src/kernels/cuda/gdn_commit.cu), a
// window of up to 16 tokens is dec_gdn_rec (gdn_window.cu: conv, norms, gates, recurrence and gated norm in one
// launch, the state read and not written), a longer one dec_gdn_gates and the prompt recurrence gdn_recurrence
// (gdn_prompt.cu) on the state in place, in pieces of up to 256 tokens. ggml-cuda has no kernels of its own for these
// ops: the graph builds them only where the context found them supported on the layers' device (llama-context.cpp,
// gdn_basalt).
//
// Keyed on the ops, their types (the op's) and the geometry Basalt's kernels take: state size 128, a block width of
// 2048, 2560 or 5120, at most 16 pending tokens, and for windows of more than 16 tokens 16 key heads and 32 or 48 value
// heads; the states, the weights and the activations in device memory. Only where Basalt's targets are built
// (GGML_CUDA_BASALT) and on a device they are built for; GGML_CUDA_BASALT_OFF=gdnwindow turns them off.

#include "common.cuh"

bool ggml_cuda_basalt_gdn_window_supported(const ggml_tensor * op, int cc);

void ggml_cuda_basalt_gdn_commit(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_basalt_gdn_window(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

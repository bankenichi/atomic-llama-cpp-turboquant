#pragma once

// GGML_OP_HC_MIX (the gated low-rank hyper-connection read, with the previous half's write folded in) on Basalt's read
// of verify windows (basalt/src/models/qwen4exp/kernels/hc_fp8_mix.cu, hc_fp8_mix_read: NInfer's FP8 gated-residual
// chain; target ggml-basalt-hc-fp8-mix). The op's arithmetic is that read's (ggml.h, ggml_hc_mix); ggml-cuda has no
// kernel of its own for it, so without this path the op runs where the scheduler puts it, and the graph builds it only
// where the context's probe found it on the layer's device (llama-context.cpp, fused_hc_mix).
//
// Keyed on the op, its types and the shape Basalt's read is compiled for, not on the architecture: n_embd 2048, 4
// streams, rank 256, the residual, block output and inject F32 and contiguous, the down and up matrices E4M3 with F32
// row scales, the inject matrix BF16 or none, all matrices in device memory. A window of more than 512 tokens runs as
// reads of 512 (a token's outputs do not depend on the window it is in). The row scales are read in BF16 (copies made
// once per matrix, exact when the scales are BF16 values, as a Basalt pack's are). Basalt's read keeps a scratch of
// two slots on each device (about 41 MiB, allocated with the first matrix it registers, outside ggml's buffers).
// On by default where Basalt's targets are built (GGML_CUDA_BASALT) and on a device they are built for;
// GGML_CUDA_BASALT_OFF=hcmix keeps the unfused ops (the probe then turns the fused read off).

#include "common.cuh"

bool ggml_cuda_basalt_hc_mix_supported(const ggml_tensor * op, int cc);
void ggml_cuda_basalt_hc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Drops the row-scale copies of the matrices (or scales) inside [base, base + size): called when a CUDA buffer is
// freed, so a matrix loaded later at one of those addresses is registered again with its own scales
void ggml_cuda_basalt_hc_forget(const void * base, size_t size);

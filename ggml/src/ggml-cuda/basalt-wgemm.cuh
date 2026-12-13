#pragma once

// MUL_MAT of FP8 E4M3 weights at decode widths on Basalt's window_gemm (basalt/src/kernels/cuda/window_gemm*.cu, a
// target of Basalt's shared layer): the matrix read once at memory speed for up to 16 activation rows, bf16 activations,
// fp32 sums, the weight scale (one per tensor or one per row, src[2]) folded into the product. Only where Basalt's
// targets are built (GGML_CUDA_BASALT) and the device is one they are built for.

#include "common.cuh"

// Basalt's shared kernels on this device: built for its compute capability, and not turned off by GGML_CUDA_BASALT_OFF
// (a comma-separated list of mechanisms, or "all"; `name` is one mechanism, e.g. "wgemm").
bool ggml_cuda_basalt_on(int cc, const char * name);

// GGML_CUDA_BASALT_LOG=1: each mechanism says once, on stderr, that it runs and on what (stderr because the tools'
// log levels may hide ggml's info lines, llama-server's among them). printf-style; `name` the mechanism.
void ggml_cuda_basalt_log_once(const char * name, const char * fmt, ...);

bool ggml_cuda_basalt_wgemm_supported(const ggml_tensor * op, int cc);

void ggml_cuda_basalt_wgemm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

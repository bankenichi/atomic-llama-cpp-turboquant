#pragma once

// Row-scaled int8 projections on Basalt's dense_sk (basalt/src/models/qwen4exp/kernels/dense_sk.cu): a MUL_MAT of
// GGML_TYPE_I8 weights [K, n_out] with an F32 row scale [n_out] in src[2] (ggml_mul_mat_ext), K 2048 or 4096. The row
// scale is folded into the kernel; src1 is quantized to q8_1 once. Opted in with GGML_CUDA_BASALT_ON=i8prompt, from 17
// columns (a prompt chunk) weights of whole 128-row tiles run on Basalt's int8 prompt GEMM instead
// (basalt/src/prefill/i8_gemm.cu: src1 as an int8 plane with one scale a row, Basalt's coarser activations).

#include "common.cuh"

bool ggml_cuda_basalt_dense_supported(const ggml_tensor * op, int cc);

void ggml_cuda_basalt_dense(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

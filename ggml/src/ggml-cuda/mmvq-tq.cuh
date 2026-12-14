#pragma once

#include "common.cuh"

// TQ3_1S / TQ4_1S weights take the kernels below; mmvq and mmq have none for them
static inline bool ggml_cuda_is_tq_weight(ggml_type type) {
    return type == GGML_TYPE_TQ3_1S || type == GGML_TYPE_TQ4_1S;
}

// Fused TQ weight mul_mat for 1 to 8 columns (decode, speculative verify): one contiguous 2D weight, F32 columns
void ggml_cuda_mul_mat_tq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// Prompt widths, TQ4_1S: the weight dequantized to F16 into a per-call scratch, then a cuBLAS GEMM
void ggml_cuda_mul_mat_tq4_1s_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

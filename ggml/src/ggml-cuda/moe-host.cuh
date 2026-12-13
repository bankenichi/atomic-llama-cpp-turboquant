#include "common.cuh"

// GGML_OP_MOE_HOST (ggml_moe_host_publish, ggml_moe_host_gather, ggml_moe_host_stream_wait, ggml_moe_host_stream_done)
bool ggml_cuda_moe_host_supported(int cc, const ggml_tensor * op);

void ggml_cuda_op_moe_host(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

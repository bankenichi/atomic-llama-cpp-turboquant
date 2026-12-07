#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"
#include "l2-hint.cuh"

#include <map>

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// fork: fusions and helpers the graph evaluator in ggml-cuda.cu runs before ggml_cuda_try_fuse
bool ggml_cuda_fusion_disabled(); // GGML_CUDA_DISABLE_FUSION (defined in ggml-cuda.cu)
int  ggml_cuda_try_glu_fwht_mmq(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
int  ggml_cuda_try_fwht_q8(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
bool ggml_cuda_try_gdn_conv_gather_skip(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
bool ggml_cuda_try_gdn_conv_fused(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
// GDN conv chain fusion counters and switch, for tests (proc addresses of the CUDA registry, ggml-cuda.cu): every
// CONCAT evaluated with the chain's state form counts once, fused from a skipped gather, fused in place, or unfused.
// override: -1 = GGML_CUDA_GDN_FUSION decides (the default), 0 = off, 1 = on
void ggml_backend_cuda_gdn_conv_stats(int64_t * fused_gathered, int64_t * fused_in_place, int64_t * unfused);
void ggml_backend_cuda_gdn_conv_reset();
void ggml_backend_cuda_gdn_conv_fusion_override(int mode);
bool ggml_cuda_try_gdn_gather_skip(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
ggml_cuda_l2_hint_t ggml_cuda_l2_hint_for_node(const ggml_cgraph * cgraph, int i);
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph, int node_idx, int node_count, const int * out_nodes,
                                          int out_count, bool is_topk_moe = false, bool allow_exact_alias = false);

// GGML_CUDA_TAIL_FUSION verification: fused results waiting for their reference
struct ggml_cuda_tail_verify_entry {
    float * scratch; int tag;
    // q8_1 check of the attn_norm output (GGML_CUDA_TAIL_FUSION=3): the fused rows and a scratch for the reference quantize
    const void * q8_fused = nullptr; void * q8_ref = nullptr; const ggml_tensor * norm_out = nullptr;
    int64_t ne0_pad = 0; int64_t nrows = 0;
};
std::map<const ggml_tensor *, ggml_cuda_tail_verify_entry> & ggml_cuda_tail_verify_pending();

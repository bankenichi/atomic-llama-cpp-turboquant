#pragma once

// A MoE layer's shared expert on a second stream beside the routed experts, as Basalt's verify runs it
// (src/models/qwen4exp/decode/verify/record_layer.cpp: the side branch forked after the router on its own stream,
// joined where the layer's combine reads it). Here the region is found in the graph: the join is an ADD named
// "ffn_out-N" of the routed experts' output and the gated shared expert ("ffn_shexp_gated-N"); the side branch is
// every node the shared expert needs and the routed experts do not, the main branch (the router, the routed and
// hosted experts) stays on the main stream. The plan keeps both branches' tensors and the side branch's inputs
// allocated until the join, so the allocator cannot give one branch's memory to the other while both run; the
// evaluator checks the placed graph again (ggml_cuda_concurrent_event::is_valid) and runs a region that fails on one
// stream, the others still on two. The side stream has the device's highest priority, as Basalt's (sh_hi_), and the
// CUDA graphs are instantiated with node priorities so the captured kernels keep it. Graphs of up to 32 tokens with
// CUDA graphs on (a verify window, a draft). On by default; GGML_CUDA_SHEXP_STREAM=0 turns it off,
// GGML_CUDA_SHEXP_STREAM_PRIO=0 keeps the second stream at the default priority.
// Written by an AI agent (Claude Opus 5.5) for the fork's owner.

#include "common.cuh"
#include "ggml-backend-impl.h"

// graph_optimize: plans the regions of cgraph and adds their allocation dependencies (before allocation)
// returns the number of regions planned; 0 leaves the stream context as it was
int ggml_cuda_shexp_stream_plan(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph,
                                ggml_backend_graph_optimize_params * params, bool use_cuda_graph);

// whether the plan is on (GGML_CUDA_SHEXP_STREAM)
bool ggml_cuda_shexp_stream_enabled();

// graph evaluation, before a capture: drops the planned regions the placed graph fails (their nodes then run on the
// main stream) and logs why, for the first drops; upstream's regions are left to its all-or-nothing check
struct ggml_cuda_stream_context;
void ggml_cuda_shexp_stream_check(ggml_cuda_stream_context & sc, const ggml_cgraph * cgraph);

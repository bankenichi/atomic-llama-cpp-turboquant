// Glue (round K of the Basalt port, design a): the CUDA backend's entry point to the multi-stream plan of
// stream-plan.hpp. Off unless GGML_CUDA_STREAM_PLAN=1; this step only builds, checks and logs the plan of each distinct
// graph, the launch on several streams is the next step. Written by an AI agent (Claude Opus 5.5).

#include "stream-plan.hpp"

#include "ggml-impl.h"

#include <cstdlib>
#include <mutex>
#include <set>
#include <tuple>

void ggml_cuda_stream_plan_log(const ggml_cgraph * cgraph) {
    static const bool on = [] {
        const char * s = getenv("GGML_CUDA_STREAM_PLAN");
        return s != nullptr && atoi(s) == 1;
    }();
    if (!on) {
        return;
    }
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(cgraph));
    if (n == 0) {
        return;
    }
    // once per distinct graph: its size, first and last node and the address of its first output
    const ggml_tensor * first = ggml_graph_node(const_cast<ggml_cgraph *>(cgraph), 0);
    const ggml_tensor * last  = ggml_graph_node(const_cast<ggml_cgraph *>(cgraph), n - 1);
    static std::mutex mutex;
    static std::set<std::tuple<int, const void *, const void *, const void *>> seen;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!seen.insert({ n, first, last, first->data }).second) {
            return;
        }
    }
    ggml_stream_plan plan;
    ggml_stream_plan_build(cgraph, ggml_stream_plan_params(), plan);
    const int n_conflicts = ggml_stream_plan_fix(cgraph, plan);
    GGML_LOG_INFO("stream plan: graph of %d nodes: %d regions, %d nodes on side streams, %zu edges, %d of them from the "
        "safety rule (%d conflicts found); plan only, not launched\n", n, plan.n_regions, plan.n_side, plan.edges.size(),
        plan.n_rule, n_conflicts);
}

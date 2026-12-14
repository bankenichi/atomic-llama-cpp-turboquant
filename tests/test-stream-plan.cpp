// The multi-stream plan of ggml-cuda/stream-plan.hpp on the CPU: its region search and the allocator-safety check
// (fork addition, Basalt port round K, design a). The plan is host code over tensor addresses, so a CPU context with
// its own memory stands in for the allocator; a reused region is simulated by pointing one tensor's data at another's.
// Written by an AI agent (Claude Opus 5.5).

#include "stream-plan.hpp"

#include "ggml.h"

#include <cstdio>

static int g_failures = 0;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); g_failures++; } } while (0)

static ggml_context * new_ctx() {
    ggml_init_params ip = { 16u << 20, nullptr, false };
    return ggml_init(ip);
}

static int node_index(ggml_cgraph * g, const ggml_tensor * t) {
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        if (ggml_graph_node(g, i) == t) {
            return i;
        }
    }
    return -1;
}

static bool has_edge(const ggml_stream_plan & p, int from, int to, bool by_rule) {
    for (const ggml_stream_plan_edge & e : p.edges) {
        if (e.from == from && e.to == to && e.by_rule == by_rule) {
            return true;
        }
    }
    return false;
}

// f -> (q1 -> q2), (k1 -> k2) -> j: one region, the k branch on a side stream, disjoint memory: no conflict
static void test_region_disjoint() {
    ggml_context * ctx = new_ctx();
    ggml_tensor * x  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_tensor * f  = ggml_scale(ctx, x, 2.0f);
    ggml_tensor * q1 = ggml_scale(ctx, f, 3.0f);
    ggml_tensor * q2 = ggml_scale(ctx, q1, 3.0f);
    ggml_tensor * k1 = ggml_scale(ctx, f, 4.0f);
    ggml_tensor * k2 = ggml_scale(ctx, k1, 4.0f);
    ggml_tensor * j  = ggml_add(ctx, q2, k2);
    ggml_cgraph * g  = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, j);

    ggml_stream_plan plan;
    ggml_stream_plan_build(g, ggml_stream_plan_params(), plan);
    CHECK(plan.n_regions == 1);
    CHECK(plan.n_side == 2);
    CHECK(plan.stream[node_index(g, q1)] == 0 && plan.stream[node_index(g, q2)] == 0);
    CHECK(plan.stream[node_index(g, k1)] == 1 && plan.stream[node_index(g, k2)] == 1);
    CHECK(plan.stream[node_index(g, j)] == 0);
    CHECK(has_edge(plan, node_index(g, f), node_index(g, k1), false));   // the side branch waits for the fork
    CHECK(has_edge(plan, node_index(g, k2), node_index(g, j), false));   // the join waits for the side branch
    std::vector<ggml_stream_plan_conflict> c;
    ggml_stream_plan_conflicts(g, plan, c);
    CHECK(c.empty());
    CHECK(ggml_stream_plan_fix(g, plan) == 0 && plan.n_rule == 0);
    ggml_free(ctx);
}

// the same graph with q2 placed over f's bytes (the allocator reusing f once the main stream is past its last reader):
// k1 on the side stream still reads f, unordered with q2 -> one conflict, fixed by an edge q2 -> k1
static void test_reuse_conflict() {
    ggml_context * ctx = new_ctx();
    ggml_tensor * x  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_tensor * f  = ggml_scale(ctx, x, 2.0f);
    ggml_tensor * q1 = ggml_scale(ctx, f, 3.0f);
    ggml_tensor * q2 = ggml_scale(ctx, q1, 3.0f);
    ggml_tensor * k1 = ggml_scale(ctx, f, 4.0f);
    ggml_tensor * k2 = ggml_scale(ctx, k1, 4.0f);
    ggml_tensor * j  = ggml_add(ctx, q2, k2);
    ggml_cgraph * g  = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, j);
    q2->data = f->data;

    ggml_stream_plan plan;
    ggml_stream_plan_build(g, ggml_stream_plan_params(), plan);
    CHECK(plan.n_regions == 1);
    std::vector<ggml_stream_plan_conflict> c;
    ggml_stream_plan_conflicts(g, plan, c);
    CHECK(c.size() == 1);
    if (c.size() == 1) {
        CHECK(c[0].a == node_index(g, q2) && c[0].b == node_index(g, k1));
    }
    CHECK(ggml_stream_plan_fix(g, plan) == 1);
    CHECK(plan.n_rule == 1);
    CHECK(has_edge(plan, node_index(g, q2), node_index(g, k1), true));
    ggml_stream_plan_conflicts(g, plan, c);
    CHECK(c.empty());
    ggml_free(ctx);
}

// three branches, two side streams; the two side outputs placed on the same bytes -> a side-side write conflict, and
// one against the main-stream node that reads the overwritten output
static void test_side_side_conflict() {
    ggml_context * ctx = new_ctx();
    ggml_tensor * x  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_tensor * f  = ggml_scale(ctx, x, 2.0f);
    ggml_tensor * a  = ggml_scale(ctx, f, 3.0f);
    ggml_tensor * b  = ggml_scale(ctx, f, 4.0f);
    ggml_tensor * c3 = ggml_scale(ctx, f, 5.0f);
    ggml_cgraph * g  = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, a);
    ggml_build_forward_expand(g, b);
    ggml_build_forward_expand(g, c3);
    ggml_tensor * ab = ggml_add(ctx, a, b);
    ggml_build_forward_expand(g, ggml_add(ctx, ab, c3));

    ggml_stream_plan plan;
    ggml_stream_plan_build(g, ggml_stream_plan_params(), plan);
    CHECK(plan.n_regions == 1);
    CHECK(plan.stream[node_index(g, a)] == 0 && plan.stream[node_index(g, b)] == 1 && plan.stream[node_index(g, c3)] == 2);
    std::vector<ggml_stream_plan_conflict> c;
    ggml_stream_plan_conflicts(g, plan, c);
    CHECK(c.empty());

    // c3 now writes b's bytes: against b (both write) and against ab on the main stream (it reads b)
    c3->data = b->data;
    ggml_stream_plan_conflicts(g, plan, c);
    CHECK(c.size() == 2);
    CHECK(ggml_stream_plan_fix(g, plan) == 2);
    CHECK(has_edge(plan, node_index(g, b), node_index(g, c3), true));
    CHECK(has_edge(plan, node_index(g, c3), node_index(g, ab), true));
    ggml_stream_plan_conflicts(g, plan, c);
    CHECK(c.empty());
    ggml_free(ctx);
}

// no region: a chain, a branch above the size bound, a fan-out wider than the side streams
static void test_no_region() {
    ggml_context * ctx = new_ctx();
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, ggml_scale(ctx, ggml_scale(ctx, x, 2.0f), 3.0f));
    ggml_stream_plan plan;
    ggml_stream_plan_build(g, ggml_stream_plan_params(), plan);
    CHECK(plan.n_regions == 0 && plan.edges.empty());

    ggml_tensor * f  = ggml_scale(ctx, x, 2.0f);
    ggml_cgraph * g2 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g2, ggml_add(ctx, ggml_scale(ctx, f, 3.0f), ggml_scale(ctx, f, 4.0f)));
    ggml_stream_plan_params small;
    small.max_branch_bytes = 16;  // the side branch's 256-byte output is above it
    ggml_stream_plan_build(g2, small, plan);
    CHECK(plan.n_regions == 0);
    ggml_stream_plan_params one;
    one.max_streams = 0;          // no side stream: a fan-out of two does not fit
    ggml_stream_plan_build(g2, one, plan);
    CHECK(plan.n_regions == 0);
    ggml_free(ctx);
}

int main() {
    test_region_disjoint();
    test_reuse_conflict();
    test_side_side_conflict();
    test_no_region();
    if (g_failures) {
        std::fprintf(stderr, "test-stream-plan: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("test-stream-plan: all checks passed\n");
    return 0;
}

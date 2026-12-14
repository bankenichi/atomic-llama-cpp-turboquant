#pragma once

// A multi-stream plan for a ggml graph and the allocator-safety check of it (fork addition, round K of the Basalt port,
// design a in docs/development/basalt-port.md). Written by an AI agent (Claude Opus 5.5).
//
// The plan generalizes the CUDA backend's concurrent_events (a fan-out of exactly three from a node named attn_norm):
// any node whose output feeds 2 to max_streams + 1 branches that meet again at one join node forms a region; the first
// branch stays on the main stream (0), the others go to side streams 1..max_streams. Edges are cross-stream orderings:
// an event recorded on the stream of `from` after it, waited on by the stream of `to` before it. Data dependencies give
// the first edges. The safety rule, checked once the allocator has placed the graph and before anything is launched:
// two nodes on different streams with no happens-before path between them must not touch overlapping bytes (one's
// output against the other's output or inputs). The allocator reuses memory by the graph's order, which only one
// stream follows, so a node on another stream can see its input overwritten or write into a region still being read.
// Each conflict gets an edge from the earlier node (graph order) to the later one, which restores the single-stream
// order for that pair and never makes a cycle (every edge points forward in the graph's topological order).
//
// CUDA-free on purpose: the plan is host code over tensor addresses, so a CPU test (tests/test-stream-plan.cpp)
// builds the same header. The CUDA backend's entry point is ggml_cuda_stream_plan_log (stream-plan.cu).

#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

struct ggml_stream_plan_params {
    int     max_streams      = 3;           // side streams; the main stream is 0
    int     max_branch_nodes = 16;          // longest branch moved to a side stream
    int64_t max_branch_bytes = 64ll << 20;  // largest output of a node on a side stream (only small kernels gain, P11)
};

struct ggml_stream_plan_edge {
    int  from;     // node index: an event is recorded on its stream after it
    int  to;       // node index: its stream waits for that event before it
    bool by_rule;  // added by the safety rule (not a data dependency)
};

struct ggml_stream_plan_conflict {
    int a;  // node indices, a < b
    int b;
};

struct ggml_stream_plan {
    std::vector<int>                   stream;  // per node: 0 main, 1..max_streams side
    std::vector<ggml_stream_plan_edge> edges;
    int n_regions = 0;  // fork/join regions planned
    int n_side    = 0;  // nodes on side streams
    int n_rule    = 0;  // edges the safety rule added
};

// nodes that launch nothing: views, reshapes, empty tensors
static inline bool ggml_stream_plan_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE;
}

// the bytes a tensor covers, [b, e); empty without data
static inline void ggml_stream_plan_range(const ggml_tensor * t, uintptr_t & b, uintptr_t & e) {
    b = (uintptr_t) t->data;
    e = t->data ? b + ggml_nbytes(t) : b;
}

static inline bool ggml_stream_plan_overlap(const ggml_tensor * x, const ggml_tensor * y) {
    uintptr_t xb, xe, yb, ye;
    ggml_stream_plan_range(x, xb, xe);
    ggml_stream_plan_range(y, yb, ye);
    return xb < xe && yb < ye && xb < ye && yb < xe;
}

// the node that produces t (through views), -1 if t is not produced inside the graph
static inline int ggml_stream_plan_producer(const std::unordered_map<const ggml_tensor *, int> & index, const ggml_tensor * t) {
    while (t) {
        auto it = index.find(t);
        if (it != index.end()) {
            return it->second;
        }
        t = t->view_src;
    }
    return -1;
}

// Finds the regions and assigns streams; the data-dependency edges follow. Does not look at addresses.
static inline void ggml_stream_plan_build(const ggml_cgraph * g, const ggml_stream_plan_params & p, ggml_stream_plan & plan) {
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(g));
    plan = ggml_stream_plan();
    plan.stream.assign(n, 0);

    std::unordered_map<const ggml_tensor *, int> index;
    index.reserve(n);
    for (int i = 0; i < n; ++i) {
        index[ggml_graph_node(const_cast<ggml_cgraph *>(g), i)] = i;
    }
    // direct dependencies (through views) and consumers of each node
    std::vector<std::vector<int>> deps(n), users(n);
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph *>(g), i);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (!t->src[s]) {
                continue;
            }
            const int j = ggml_stream_plan_producer(index, t->src[s]);
            if (j >= 0 && j < i && std::find(deps[i].begin(), deps[i].end(), j) == deps[i].end()) {
                deps[i].push_back(j);
                users[j].push_back(i);
            }
        }
        if (t->view_src) {
            const int j = ggml_stream_plan_producer(index, t->view_src);
            if (j >= 0 && j < i && std::find(deps[i].begin(), deps[i].end(), j) == deps[i].end()) {
                deps[i].push_back(j);
                users[j].push_back(i);
            }
        }
    }

    std::vector<bool> taken(n, false);
    for (int f = 0; f < n; ++f) {
        const int n_br = (int) users[f].size();
        if (n_br < 2 || n_br > p.max_streams + 1 || taken[f]) {
            continue;
        }
        // grow each branch from one consumer of f: a node joins the branch of its dependency when all of its
        // dependencies are in that branch, in f, or before f; the first node that needs two branches is the join
        std::vector<int> branch_of(n, -1);
        std::vector<int> size(n_br, 0);
        bool ok = true;
        int  join = -1;
        for (int k = 0; k < n_br; ++k) {
            branch_of[users[f][k]] = k;
        }
        for (int i = f + 1; i < n && ok; ++i) {
            int b = branch_of[i];
            bool other = false;  // depends on a node after f that is in no branch
            for (int j : deps[i]) {
                if (j <= f) {
                    continue;
                }
                if (branch_of[j] < 0) {
                    other = true;
                } else if (b < 0) {
                    b = branch_of[j];
                } else if (b != branch_of[j]) {
                    join = i;
                    break;
                }
            }
            if (join >= 0) {
                break;
            }
            if (b < 0) {
                // a node that belongs to no branch inside the region: keep the region simple, give up on it
                if (!deps[i].empty() || i == f + 1) {
                    ok = false;
                }
                continue;
            }
            if (other || taken[i]) {
                ok = false;
                break;
            }
            branch_of[i] = b;
            const ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph *>(g), i);
            if (++size[b] > p.max_branch_nodes || (b > 0 && !ggml_stream_plan_noop(t) && (int64_t) ggml_nbytes(t) > p.max_branch_bytes)) {
                ok = false;
            }
        }
        if (!ok || join < 0) {
            continue;
        }
        // every branch must have a node and every node between f and the join must be in a branch
        for (int k = 0; k < n_br && ok; ++k) {
            ok = size[k] > 0;
        }
        for (int i = f + 1; i < join && ok; ++i) {
            ok = branch_of[i] >= 0;
        }
        if (!ok) {
            continue;
        }
        for (int i = f + 1; i < join; ++i) {
            plan.stream[i] = branch_of[i];  // branch 0 stays on the main stream
            taken[i]       = true;
            plan.n_side   += branch_of[i] > 0 && !ggml_stream_plan_noop(ggml_graph_node(const_cast<ggml_cgraph *>(g), i));
        }
        taken[f] = taken[join] = true;
        plan.n_regions++;
    }

    // data-dependency edges between streams
    for (int i = 0; i < n; ++i) {
        for (int j : deps[i]) {
            if (plan.stream[j] != plan.stream[i]) {
                plan.edges.push_back({ j, i, false });
            }
        }
    }
}

// The pairs that break the safety rule: on different streams, not ordered by program order and edges, overlapping bytes.
static inline void ggml_stream_plan_conflicts(const ggml_cgraph * g, const ggml_stream_plan & plan,
        std::vector<ggml_stream_plan_conflict> & out) {
    out.clear();
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(g));
    int n_streams = 1;
    for (int s : plan.stream) {
        n_streams = std::max(n_streams, s + 1);
    }
    if (n_streams == 1) {
        return;
    }
    // vector clocks: vc[i][s] is the last position on stream s that happens before node i (or is i); -1 none
    std::vector<int> pos(n), last(n_streams, -1), count(n_streams, 0);
    std::vector<std::vector<int>> in(n);
    for (const ggml_stream_plan_edge & e : plan.edges) {
        in[e.to].push_back(e.from);
    }
    std::vector<std::vector<int>> vc(n, std::vector<int>(n_streams, -1));
    for (int i = 0; i < n; ++i) {
        const int s = plan.stream[i];
        pos[i] = count[s]++;
        if (last[s] >= 0) {
            vc[i] = vc[last[s]];
        }
        for (int j : in[i]) {
            for (int k = 0; k < n_streams; ++k) {
                vc[i][k] = std::max(vc[i][k], vc[j][k]);
            }
        }
        vc[i][s] = pos[i];
        last[s]  = i;
    }
    const auto ordered = [&](int a, int b) {
        return vc[b][plan.stream[a]] >= pos[a] || vc[a][plan.stream[b]] >= pos[b];
    };
    const auto touches = [](const ggml_tensor * x, const ggml_tensor * y) {
        if (ggml_stream_plan_overlap(x, y)) {
            return true;  // both write
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if ((y->src[s] && ggml_stream_plan_overlap(x, y->src[s])) || (x->src[s] && ggml_stream_plan_overlap(x->src[s], y))) {
                return true;  // one writes what the other reads
            }
        }
        return false;
    };
    for (int a = 0; a < n; ++a) {
        if (plan.stream[a] == 0) {
            continue;  // pairs need a side-stream node; it is a, or b below
        }
        const ggml_tensor * ta = ggml_graph_node(const_cast<ggml_cgraph *>(g), a);
        if (ggml_stream_plan_noop(ta)) {
            continue;
        }
        for (int b = 0; b < n; ++b) {
            if (b == a || plan.stream[b] == plan.stream[a] || (plan.stream[b] != 0 && b < a)) {
                continue;  // side-side pairs once
            }
            const ggml_tensor * tb = ggml_graph_node(const_cast<ggml_cgraph *>(g), b);
            if (ggml_stream_plan_noop(tb) || ordered(a, b) || !touches(ta, tb)) {
                continue;
            }
            out.push_back({ std::min(a, b), std::max(a, b) });
        }
    }
}

// Applies the safety rule until no conflict is left; returns the number of conflicts found the first time.
static inline int ggml_stream_plan_fix(const ggml_cgraph * g, ggml_stream_plan & plan) {
    std::vector<ggml_stream_plan_conflict> c;
    ggml_stream_plan_conflicts(g, plan, c);
    const int first = (int) c.size();
    while (!c.empty()) {
        // an edge per conflict: each orders its pair as the graph does, so all of them can be added at once
        for (const ggml_stream_plan_conflict & x : c) {
            plan.edges.push_back({ x.a, x.b, true });
            plan.n_rule++;
        }
        ggml_stream_plan_conflicts(g, plan, c);
    }
    return first;
}

// CUDA backend entry point (stream-plan.cu): with GGML_CUDA_STREAM_PLAN=1, builds and checks the plan of each distinct
// graph once and logs it. This step launches nothing differently.
void ggml_cuda_stream_plan_log(const ggml_cgraph * cgraph);

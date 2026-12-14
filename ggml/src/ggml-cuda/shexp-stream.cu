// The shared expert on a second stream beside the routed experts (see shexp-stream.cuh).
// Written by an AI agent (Claude Opus 5.5) for the fork's owner.

#include "shexp-stream.cuh"
#include "graph.cuh"

#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

bool ggml_cuda_shexp_stream_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_SHEXP_STREAM");
        return e == nullptr || atoi(e) != 0; // on since its run on the card; GGML_CUDA_SHEXP_STREAM=0 turns it off
    }();
    return on;
}

bool ggml_cuda_shexp_stream_priority(int * prio) {
    // Basalt runs the side branch on a stream of the device's highest priority (record_layer.cpp: sh_hi_), so its
    // kernels take the SMs the routed experts leave first; GGML_CUDA_SHEXP_STREAM_PRIO=0 gives it the default priority
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_SHEXP_STREAM_PRIO");
        return ggml_cuda_shexp_stream_enabled() && (e == nullptr || atoi(e) != 0);
    }();
    if (on && prio != nullptr) {
        int least = 0, greatest = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        *prio = greatest;
    }
    return on;
}

static bool shexp_is_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE;
}

// the graph nodes after node lo that t needs (t included), through srcs and view sources. A node's sources come
// before it in the graph, so every path from t to a node after lo stays after lo: the walk stops there and finds the
// same ancestors in (lo, t] as a walk of the whole graph, at the cost of one layer instead of all the layers before.
static void shexp_ancestors(const ggml_tensor * t, const std::unordered_map<const ggml_tensor *, int> & idx, int lo,
                            std::unordered_set<const ggml_tensor *> & out) {
    std::vector<const ggml_tensor *> stack = { t };
    while (!stack.empty()) {
        const ggml_tensor * x = stack.back();
        stack.pop_back();
        if (x == nullptr) {
            continue;
        }
        const auto it = idx.find(x);
        if (it == idx.end() || it->second <= lo || !out.insert(x).second) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            stack.push_back(x->src[s]);
        }
        stack.push_back(x->view_src);
    }
}

int ggml_cuda_shexp_stream_plan(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph,
                                ggml_backend_graph_optimize_params * params, bool use_cuda_graph) {
    static int  n_logged  = 0;     // lines for joins that should have had a region, the first few only
    static bool announced = false; // one line the first time a graph gets regions
    if (!ggml_cuda_shexp_stream_enabled() || !use_cuda_graph) {
        return 0;
    }
    constexpr int64_t max_tokens = 32;
    int n_join = 0, r_rows = 0, r_name = 0, r_fork = 0, r_side = 0, r_order = 0;

    // most graphs (a prompt's, a model without a shared expert) have no join of few enough rows: no node map for those
    bool any = false;
    for (int j = 0; j < cgraph->n_nodes && !any; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        any = t->op == GGML_OP_ADD && ggml_nrows(t) <= max_tokens && strncmp(t->name, "ffn_out-", 8) == 0;
    }
    if (!any) {
        return 0;
    }

    std::unordered_map<const ggml_tensor *, int> idx;
    idx.reserve(cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        idx[cgraph->nodes[i]] = i;
    }

    struct region {
        int fork, join;
        std::vector<char> side; // per node in (fork, join): on the side stream
    };
    std::vector<region> regions;

    int prev_join = -1; // a region lies after the previous layer's join: the ancestor walks stop there
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        ggml_tensor * join = cgraph->nodes[j];
        if (join->op != GGML_OP_ADD || strncmp(join->name, "ffn_out-", 8) != 0) {
            continue;
        }
        const int lo = prev_join;
        prev_join    = j;
        n_join++;
        if (ggml_nrows(join) > max_tokens) {
            r_rows++;
            continue;
        }
        const ggml_tensor * side_out = nullptr;
        const ggml_tensor * main_out = nullptr;
        for (int s = 0; s < 2; ++s) {
            const ggml_tensor * a = join->src[s];
            const ggml_tensor * b = join->src[1 - s];
            if (a != nullptr && b != nullptr && strncmp(a->name, "ffn_shexp_gated-", 16) == 0) {
                side_out = a;
                main_out = b;
            }
        }
        if (side_out == nullptr || idx.find(side_out) == idx.end() || idx.find(main_out) == idx.end()) {
            r_name++;
            continue;
        }
        std::unordered_set<const ggml_tensor *> a_side, a_main;
        shexp_ancestors(side_out, idx, lo, a_side);
        shexp_ancestors(main_out, idx, lo, a_main);
        // the fork: the last node both branches need, moved back over views to a node the evaluator computes (none
        // after the previous join: no region)
        int fork = -1;
        for (const ggml_tensor * t : a_side) {
            if (a_main.count(t)) {
                fork = std::max(fork, idx[t]);
            }
        }
        while (fork >= 0 && shexp_is_noop(cgraph->nodes[fork])) {
            --fork;
        }
        if (fork < 0 || fork >= j - 1) {
            r_fork++;
            continue;
        }
        region r;
        r.fork = fork;
        r.join = j;
        r.side.assign((size_t) (j - fork - 1), 0);
        int n_side = 0;
        bool side_mm = false;
        for (int i = fork + 1; i < j; ++i) {
            const ggml_tensor * t = cgraph->nodes[i];
            if (a_side.count(t) && !a_main.count(t)) {
                r.side[(size_t) (i - fork - 1)] = 1;
                n_side++;
                side_mm = side_mm || t->op == GGML_OP_MUL_MAT;
            }
        }
        // the main branch must not read the side branch (only the join does)
        bool ok = n_side > 0 && side_mm;
        for (int i = fork + 1; i < j && ok; ++i) {
            if (r.side[(size_t) (i - fork - 1)]) {
                continue;
            }
            const ggml_tensor * t = cgraph->nodes[i];
            for (int s = 0; s < GGML_MAX_SRC + 1 && ok; ++s) {
                const ggml_tensor * src = s < GGML_MAX_SRC ? t->src[s] : t->view_src;
                const auto it = src != nullptr ? idx.find(src) : idx.end();
                if (it != idx.end() && it->second > fork && it->second < j && r.side[(size_t) (it->second - fork - 1)]) {
                    ok = false;
                }
            }
        }
        // the side branch's nodes are contiguous and come after the main branch's (the graph's build order): a
        // fusion of the main branch's last nodes then cannot reach into the side branch's first
        int first_side = -1, last_main = -1;
        for (int i = fork + 1; i < j; ++i) {
            if (r.side[(size_t) (i - fork - 1)]) {
                first_side = first_side < 0 ? i : first_side;
            } else if (!shexp_is_noop(cgraph->nodes[i])) {
                last_main = i;
            }
        }
        if (!ok) {
            r_side++;
            continue;
        }
        ok = first_side > last_main;
        for (int i = first_side; i < j && ok; ++i) {
            ok = r.side[(size_t) (i - fork - 1)] || shexp_is_noop(cgraph->nodes[i]);
        }
        if (!ok) {
            r_order++;
            continue;
        }
        regions.push_back(std::move(r));
    }
    // a join that got no region while others did, or whose branches overlap: the plan's rules missed a graph shape (a
    // split that holds a join but not its fork, at a split boundary, is expected)
    if ((r_side + r_order > 0 || (r_fork > 0 && !regions.empty())) && n_logged < 4) {
        n_logged++;
        GGML_LOG_WARN("%s: graph of %d nodes: %zu regions of %d joins (skipped: %d over %d rows, %d without the "
                      "shared expert, %d without a fork, %d main reads side, %d out of order)\n", __func__,
                      cgraph->n_nodes, regions.size(), n_join, r_rows, (int) max_tokens, r_name, r_fork, r_side,
                      r_order);
    }
    // debugging: GGML_CUDA_SHEXP_STREAM_ONLY=k keeps the k-th region only; GGML_CUDA_SHEXP_STREAM_DUMP=k puts the k-th
    // (kept) region's nodes on the log, once per graph size
    static const int only = [] {
        const char * e = getenv("GGML_CUDA_SHEXP_STREAM_ONLY");
        return e != nullptr ? atoi(e) : -1;
    }();
    static const int dump = [] {
        const char * e = getenv("GGML_CUDA_SHEXP_STREAM_DUMP");
        return e != nullptr ? atoi(e) : -1;
    }();
    if (only >= 0) {
        if (only >= (int) regions.size()) {
            return 0;
        }
        region keep = std::move(regions[(size_t) only]);
        regions.clear();
        regions.push_back(std::move(keep));
    }
    if (!regions.empty() && !announced) {
        announced = true;
        GGML_LOG_INFO("%s: the shared expert on a second stream: %zu regions of %d joins in a graph of %d nodes\n",
                      __func__, regions.size(), n_join, cgraph->n_nodes);
    }
    static std::unordered_set<int> dumped;
    if (dump >= 0 && dump < (int) regions.size() && dumped.insert(cgraph->n_nodes).second) {
        const region & r = regions[(size_t) dump];
        GGML_LOG_WARN("%s: graph of %d nodes, region %d: fork %d %s (%s), join %d %s\n", __func__, cgraph->n_nodes, dump,
                      r.fork, cgraph->nodes[r.fork]->name, ggml_op_name(cgraph->nodes[r.fork]->op), r.join,
                      cgraph->nodes[r.join]->name);
        for (int i = r.fork + 1; i < r.join; ++i) {
            const ggml_tensor * t = cgraph->nodes[i];
            GGML_LOG_WARN("  %5d %c %-14s %-34s <- %s | %s\n", i, r.side[(size_t) (i - r.fork - 1)] ? 'S' : 'M',
                          ggml_op_name(t->op), t->name, t->src[0] ? t->src[0]->name : "-",
                          t->src[1] ? t->src[1]->name : "-");
        }
    }

    ggml_cuda_stream_context & sc = ctx.stream_context();
    sc.reset();
    for (const region & r : regions) {
        ggml_cuda_concurrent_event ev(1);
        ev.join_node  = cgraph->nodes[r.join];
        ev.contiguous = true;
        for (int i = r.fork + 1; i < r.join; ++i) {
            ggml_tensor * t = cgraph->nodes[i];
            const bool side = r.side[(size_t) (i - r.fork - 1)] != 0;
            ev.stream_mapping[t] = side ? 1 : 0;
            ev.original_order.push_back(t);
            if (side) {
                ev.side_last = t;
            }
            // both branches' tensors stay allocated until the join: neither branch takes the other's memory
            params->add_alloc_dep(params->user_data, t, cgraph->nodes[r.join]);
            // and everything either branch reads from outside the region: freed at its last reader in the main
            // branch, a tensor's memory would go to a side branch's tensor (allocated after it in graph order) that
            // the side stream writes while the main stream has not read it yet. Not only the graph's nodes: the
            // scheduler's copies of a split's inputs are freed at their last reader too (on Qwen3.5/4 MoE the state
            // gathers of the next GDN layer, by the copied rs_s_copy / rs_rep_cols, sit in layer 0's main branch, and
            // without this the side branch's first output took their memory: an illegal access a few captures in).
            // Tensors with memory of their own (weights, states) are not the allocator's.
            for (int s = 0; s < GGML_MAX_SRC + 1; ++s) {
                ggml_tensor * src = s < GGML_MAX_SRC ? t->src[s] : t->view_src;
                if (src == nullptr || src->data != nullptr) {
                    continue;
                }
                const auto it = idx.find(src);
                if (it == idx.end() || it->second <= r.fork) {
                    params->add_alloc_dep(params->user_data, src, cgraph->nodes[r.join]);
                }
            }
        }
        sc.concurrent_events.emplace(cgraph->nodes[r.fork], std::move(ev));
    }
    return (int) regions.size();
}

void ggml_cuda_shexp_stream_check(ggml_cuda_stream_context & sc, const ggml_cgraph * cgraph) {
    static int n_logged = 0; // the first drops only: a graph is checked at each capture
    for (auto it = sc.concurrent_events.begin(); it != sc.concurrent_events.end();) {
        if (!it->second.contiguous) {
            ++it;
            continue;
        }
        const char *        why = nullptr;
        const ggml_tensor * at  = nullptr;
        if (it->second.is_valid(&why, &at)) {
            ++it;
            continue;
        }
        if (n_logged < 8) {
            n_logged++;
            GGML_LOG_WARN("%s: graph of %d nodes: region after %s dropped: %s at %s (%s)\n", __func__,
                          cgraph->n_nodes, it->first->name, why, at ? at->name : "?", at ? ggml_op_name(at->op) : "?");
        }
        it = sc.concurrent_events.erase(it);
    }
}

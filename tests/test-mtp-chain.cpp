// The chained MTP draft (LLAMA_MTP_CHAIN=1, llama_set_mtp_chain) against one decode per draft, on the CPU.
// Fork test (Basalt port design e, 2026-12-13). Written by an AI agent (Claude Opus 5.5).
//
//   test-mtp-chain MODEL_DIR [--gpu]
//
// MODEL_DIR holds qwen35-dense-mtp.gguf (test-llama-archs -a "^qwen35$" --mtp -o MODEL_DIR): a random Qwen3.5 dense
// model with one NextN block, the head the chain graph (qwen35 graph_mtp::build_chain) supports.
//
// Three MTP contexts on that model run the same rounds of drafting, as common/speculative.cpp's MTP driver does:
// the deferred catch-up rows and the anchor, then n drafts; after each round the draft cells are removed (the server
// does so right after drafting) and a number of the drafts count as accepted, so the next round's catch-up rows are
// those positions with new trunk states. Context L drafts with one decode per draft (the loop: argmax of the logits,
// its h_nextn row into the next decode); context C with one chain decode per round; context T the same with each
// step's top 10 logits as an output (llama_set_mtp_chain_top_k, the host-side cut of p_min and
// --spec-draft-cumulative).
//
// Checked: C's and T's drafts equal L's in every round; the probability the loop's sampler gives each draft
// (common_mtp_top_p over the whole vocabulary) equals the one computed from T's 10 logits; C and T reuse their
// graph for every round whose batch shape they have seen before (llama_perf_context n_reused), so a chain decode
// builds no graph once its shape is cached.
//
// Round K3, D3 (2026-12-14): the loop context's plain decodes run on one graph per row count (mtp_shape_graphs). A
// fourth context L0 with them off (LLAMA_MTP_SHAPE_GRAPHS=0) takes the same decodes: L's logits and h_nextn rows equal
// L0's bit for bit, and L builds at most one graph per row count over the rounds (L0 rebuilds as the shape alternates).
#include "common.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "../common/speculative-mtp-rule.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : ""); // an empty value removes it
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static llama_context * mtp_context(llama_model * model, bool shape_graphs = true) {
    set_env("LLAMA_MTP_SHAPE_GRAPHS", shape_graphs ? nullptr : "0"); // read when the context is created
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256;
    cp.n_batch         = 64;
    cp.n_ubatch        = 64;
    cp.n_seq_max       = 1;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.kv_unified      = false; // a unified cache attends through kv_rows, which the chain does not take
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        throw std::runtime_error("cannot create an MTP context");
    }
    llama_set_embeddings_nextn(ctx, true, /*masked*/ true);
    set_env("LLAMA_MTP_SHAPE_GRAPHS", nullptr);
    return ctx;
}

struct row {
    llama_token tok;
    llama_pos   pos;
    const float * h;
};

static void decode(llama_context * ctx, const std::vector<row> & rows, int i_out, size_t n_state) {
    common_batch batch(ctx);
    for (size_t i = 0; i < rows.size(); ++i) {
        const int idx = batch.add(rows[i].tok, rows[i].pos, 0, (int) i == i_out);
        if (!batch.set_embd_state(idx, { rows[i].h, 1, n_state })) {
            throw std::runtime_error("the MTP context does not take a state");
        }
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        throw std::runtime_error("decode failed");
    }
}

static int argmax(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i] > v[best]) {
            best = i;
        }
    }
    return best;
}

static int run(const std::string & path, bool gpu) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = gpu ? 999 : 0; // --gpu: the deferred run on the card (CTest runs the CPU)
    mp.load_mtp     = true;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "FAIL: %s does not load\n", path.c_str());
        return 1;
    }
    const size_t n_state = (size_t) llama_model_n_embd_out(model);
    const int    n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context * ctx_l  = mtp_context(model);
    llama_context * ctx_l0 = mtp_context(model, /*shape_graphs*/ false);
    llama_context * ctx_c  = mtp_context(model);
    llama_context * ctx_t  = mtp_context(model);
    int n_fail = 0;
    if ((llama_mtp_chain_support(ctx_c) & 1) == 0) {
        std::fprintf(stderr, "FAIL: the chain is not available on the MTP context\n");
        ++n_fail;
    }
    llama_set_mtp_chain_top_k(ctx_t, 10);

    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_int_distribution<int> any_token(0, n_vocab - 1);
    auto states = [&](int n) {
        std::vector<float> s((size_t) n * n_state);
        for (auto & x : s) {
            x = normal(rng);
        }
        return s;
    };

    // the prompt: 6 positions, decoded in all three contexts
    const int n_prompt = 6;
    std::vector<float> h_prompt = states(n_prompt);
    std::vector<row> prompt;
    for (int i = 0; i < n_prompt; ++i) {
        prompt.push_back({ any_token(rng), i, h_prompt.data() + (size_t) i * n_state });
    }
    for (llama_context * ctx : { ctx_l, ctx_l0, ctx_c, ctx_t }) {
        decode(ctx, prompt, n_prompt - 1, n_state);
    }

    // L's decodes, repeated on L0: the same logits and h_nextn row bit for bit
    int n_l = 0;          // L's decodes in the rounds
    int n_l_differ = 0;   // of those, the ones whose output row differs from L0's
    std::set<int> shapes_l;
    const int n_reused_l0  = llama_perf_context(ctx_l).n_reused;
    const int n_reused_l00 = llama_perf_context(ctx_l0).n_reused;
    auto decode_l = [&](const std::vector<row> & rows, int i_out) {
        decode(ctx_l,  rows, i_out, n_state);
        decode(ctx_l0, rows, i_out, n_state);
        ++n_l;
        shapes_l.insert((int) rows.size());
        const float * a  = llama_get_logits_ith(ctx_l, i_out);
        const float * b  = llama_get_logits_ith(ctx_l0, i_out);
        const float * ha = llama_get_embeddings_nextn_ith(ctx_l, i_out);
        const float * hb = llama_get_embeddings_nextn_ith(ctx_l0, i_out);
        if (!a || !b || !ha || !hb || std::memcmp(a, b, (size_t) n_vocab * sizeof(float)) != 0 ||
                std::memcmp(ha, hb, n_state * sizeof(float)) != 0) {
            ++n_l_differ;
        }
    };

    // rounds: accepted drafts per round (repeats, so cached shapes come back)
    const int n_draft = 4;
    const std::vector<int> accepted = { 1, 1, 2, 2, 1, 3, 3, 0, 0, 2, 4, 4, 1 };
    llama_pos pos0 = n_prompt;
    llama_token id_last = any_token(rng);
    std::vector<float> pending_h = states(1);
    std::vector<llama_token> catch_tok;   // the previous round's id_last and accepted drafts
    std::vector<float>       catch_h;
    std::set<int>            shapes;
    const int n_reused_c0 = llama_perf_context(ctx_c).n_reused;
    const int n_reused_t0 = llama_perf_context(ctx_t).n_reused;
    int n_compared = 0;
    double p_worst = 0.0;

    for (size_t r = 0; r < accepted.size(); ++r) {
        const int  n_catch = (int) catch_tok.size();
        const llama_pos pos_catch = pos0 - n_catch;
        std::vector<row> lead;
        for (int k = 0; k < n_catch; ++k) {
            lead.push_back({ catch_tok[k], pos_catch + k, catch_h.data() + (size_t) k * n_state });
        }
        lead.push_back({ id_last, pos0, pending_h.data() });
        shapes.insert(n_catch + n_draft);

        // L: one decode per draft
        std::vector<llama_token> d_loop;
        std::vector<float>       p_loop;
        std::vector<std::vector<float>> top_loop; // each step's 10 highest logits, descending (shown on a failure)
        std::vector<float>       h_prev(n_state);
        for (int j = 0; j < n_draft; ++j) {
            if (j == 0) {
                decode_l(lead, (int) lead.size() - 1);
            } else {
                decode_l({ { d_loop.back(), pos0 + j, h_prev.data() } }, 0);
            }
            const int     i_out  = j == 0 ? (int) lead.size() - 1 : 0;
            const float * logits = llama_get_logits_ith(ctx_l, i_out);
            const float * h      = llama_get_embeddings_nextn_ith(ctx_l, i_out);
            if (!logits || !h) {
                throw std::runtime_error("the loop's decode has no logits or h_nextn row");
            }
            d_loop.push_back(argmax(logits, n_vocab));
            p_loop.push_back(common_mtp_top_p(logits, n_vocab, 10));
            std::vector<float> l(logits, logits + n_vocab);
            std::partial_sort(l.begin(), l.begin() + 10, l.end(), std::greater<float>());
            top_loop.emplace_back(l.begin(), l.begin() + 10);
            h_prev.assign(h, h + n_state);
        }

        // C and T: one chain decode
        for (llama_context * ctx : { ctx_c, ctx_t }) {
            std::vector<row> rows = lead;
            for (int j = 1; j < n_draft; ++j) {
                rows.push_back({ id_last, pos0 + j, pending_h.data() }); // placeholders: the graph writes their K/V
            }
            llama_set_mtp_chain(ctx, n_draft);
            decode(ctx, rows, (int) lead.size() - 1, n_state);
            llama_set_mtp_chain(ctx, 0);
            const llama_token * ids = llama_get_mtp_chain_ids(ctx);
            int32_t k = -1;
            const float * top = llama_get_mtp_chain_top(ctx, &k);
            const bool with_top = ctx == ctx_t;
            bool ok = ids != nullptr && (with_top ? (top != nullptr && k == 10) : (top == nullptr && k == 0));
            for (int j = 0; ok && j < n_draft; ++j) {
                ok = ids[j] == d_loop[j];
                if (ok && with_top) {
                    const float p = common_mtp_top_p(top + (size_t) j * k, k, 10);
                    const double rel = std::fabs((double) p - p_loop[j]) / std::max(1e-30, (double) p_loop[j]);
                    p_worst = std::max(p_worst, rel);
                    ok = rel <= 1e-6;
                }
            }
            if (!ok) {
                std::fprintf(stderr, "FAIL round %zu (%s): chain drafts", r, with_top ? "T" : "C");
                for (int j = 0; ids && j < n_draft; ++j) {
                    std::fprintf(stderr, " %d", ids[j]);
                }
                std::fprintf(stderr, ", loop drafts");
                for (int j = 0; j < n_draft; ++j) {
                    std::fprintf(stderr, " %d (p %.6f)", d_loop[j], p_loop[j]);
                }
                std::fprintf(stderr, ", top k %d\n", k);
                for (int j = 0; top && j < n_draft; ++j) {
                    std::vector<float> c(top + (size_t) j * k, top + (size_t) (j + 1) * k);
                    std::sort(c.begin(), c.end(), std::greater<float>());
                    std::vector<float> l = top_loop[j];
                    std::fprintf(stderr, "  step %d: chain top", j);
                    for (float x : c) { std::fprintf(stderr, " %.5f", x); }
                    std::fprintf(stderr, "\n          loop top ");
                    for (float x : l) { std::fprintf(stderr, " %.5f", x); }
                    std::fprintf(stderr, "\n");
                }
                ++n_fail;
            }
            ++n_compared;
        }

        // the server removes the draft cells right after drafting; the verify then accepts a drafts
        for (llama_context * ctx : { ctx_l, ctx_l0, ctx_c, ctx_t }) {
            if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, pos0, -1)) {
                throw std::runtime_error("seq_rm failed");
            }
        }
        const int a = accepted[r];
        catch_tok.assign(1, id_last);
        catch_tok.insert(catch_tok.end(), d_loop.begin(), d_loop.begin() + a);
        catch_h = states(a + 1);
        pos0 += a + 1;
        id_last   = any_token(rng);
        pending_h = states(1);
    }

    const int n_rounds    = (int) accepted.size();
    const int want_reused = n_rounds - (int) shapes.size();
    const int reused_c    = llama_perf_context(ctx_c).n_reused - n_reused_c0;
    const int reused_t    = llama_perf_context(ctx_t).n_reused - n_reused_t0;
    const bool reuse_ok   = reused_c == want_reused && reused_t == want_reused;
    std::printf("%s chain drafts against one decode per draft: %d chain decodes compared over %d rounds of %d drafts, "
                "top probability from the 10 chain logits against the loop's sampler %.3g (bound 1e-6)\n",
                n_fail == 0 ? "ok  " : "FAIL", n_compared, n_rounds, n_draft, p_worst);
    std::printf("%s graph reuse: %d rounds, %zu batch shapes, reused %d (C) and %d (T), expected %d\n",
                reuse_ok ? "ok  " : "FAIL", n_rounds, shapes.size(), reused_c, reused_t, want_reused);
    n_fail += !reuse_ok;

    // the loop's plain decodes on one graph per row count: L builds at most one graph per row count it decodes
    const int  built_l  = n_l - (llama_perf_context(ctx_l).n_reused - n_reused_l0);
    const int  built_l0 = n_l - (llama_perf_context(ctx_l0).n_reused - n_reused_l00);
    const bool shape_ok = n_l_differ == 0 && built_l <= (int) shapes_l.size();
    std::printf("%s per-shape draft graphs: %d plain decodes of %zu row counts, %d built (at most %zu; %d without them), "
                "%d output rows differ from the context without them\n",
                shape_ok ? "ok  " : "FAIL", n_l, shapes_l.size(), built_l, shapes_l.size(), built_l0, n_l_differ);
    n_fail += !shape_ok;

    llama_free(ctx_t);
    llama_free(ctx_c);
    llama_free(ctx_l0);
    llama_free(ctx_l);
    llama_model_free(model);
    return n_fail;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s MODEL_DIR [--gpu] (test-llama-archs -a \"^qwen35$\" --mtp -o MODEL_DIR)\n", argv[0]);
        return 1;
    }
    const fs::path path = fs::path(argv[1]) / "qwen35-dense-mtp.gguf";
    if (!fs::exists(path)) {
        std::fprintf(stderr, "FAIL: %s missing (test-llama-archs -a \"^qwen35$\" --mtp -o %s writes it)\n",
                     path.string().c_str(), argv[1]);
        return 1;
    }
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, nullptr);
    int n_fail = 0;
    try {
        n_fail = run(path.string(), argc > 2 && std::string(argv[2]) == "--gpu");
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        n_fail = 1;
    }
    llama_backend_free();
    if (n_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", n_fail);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}

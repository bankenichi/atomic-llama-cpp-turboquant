// The MTP draft head's next-step state (h_nextn) with masked extraction must be the state of the output rows.
//
//   test-mtp-nextn-rows MODEL_DIR
//
// MODEL_DIR holds the random MTP models of test-llama-archs --mtp -o (qwen35moe-moe-mtp.gguf, Qwen3.6-35B-A3B's
// head; qwen4exp-moe-mtp.gguf, Flash-Next's). The draft-mtp driver (common/speculative.cpp) sets masked nextn
// extraction on its MTP context, and llama_context then copies the first n_outputs rows of the graph's t_h_nextn. A
// graph_mtp that publishes every row of the ubatch there (as qwen35moe's did) hands the next draft step the state of
// the batch's first rows instead of its output rows whenever an output row is not among the first rows: the deferred
// catch-up rows decoded together with the first draft row. Drafting then continues from the wrong state, which shows
// only as lower acceptance at depth >= 2.
//
// Checked on the CPU for each model: one batch of 6 positions (token and a random trunk state each) with outputs at
// rows 2 and 5 in two fresh MTP contexts, unmasked (h_nextn of every row) and masked (h_nextn of the output rows).
// The masked rows must equal the unmasked rows 2 and 5 (same graph, same arithmetic per row), and the unmasked rows
// 0 and 1 must differ from them, so that a graph publishing the first rows fails.
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<float> nextn_rows(llama_model * model, bool masked, const std::vector<int> & outputs,
                                     int n_tokens, int64_t * n_rows_out) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        throw std::runtime_error("cannot create an MTP context");
    }
    llama_set_embeddings_nextn(ctx, true, masked);

    const size_t n_state = (size_t) llama_model_n_embd_out(model);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> state(n_tokens*n_state);
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (auto & x : state) { x = normal(rng); }
    common_batch batch(ctx);
    for (int i = 0; i < n_tokens; ++i) {
        const bool out = std::find(outputs.begin(), outputs.end(), i) != outputs.end();
        batch.add((llama_token) ((7*i + 3) % n_vocab), (llama_pos) i, 0, out);
        if (!batch.set_embd_state(i, { state.data() + i*n_state, 1, n_state })) {
            throw std::runtime_error("the MTP context does not take a state");
        }
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        throw std::runtime_error("decode failed");
    }
    const int64_t n_rows = masked ? (int64_t) outputs.size() : n_tokens;
    const float * h = llama_get_embeddings_nextn(ctx);
    if (h == nullptr) {
        throw std::runtime_error("no nextn embeddings");
    }
    std::vector<float> rows(h, h + n_rows*n_state);
    llama_free(ctx);
    *n_rows_out = n_rows;
    return rows;
}

// max |a - b| over max |b|, over one row of n values
static double rel_diff(const float * a, const float * b, size_t n) {
    double d = 0.0, m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        d = std::max(d, (double) std::fabs(a[i] - b[i]));
        m = std::max(m, (double) std::fabs(b[i]));
    }
    return m > 0.0 ? d/m : d;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s MODEL_DIR (the models of test-llama-archs --mtp -o)\n", argv[0]);
        return 1;
    }
    const fs::path dir = argv[1];
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, nullptr);

    int n_fail = 0;
    for (const char * file : { "qwen35moe-moe-mtp.gguf", "qwen4exp-moe-mtp.gguf" }) {
        const std::string path = (dir / file).string();
        if (!fs::exists(path)) {
            std::fprintf(stderr, "FAIL %s: missing (test-llama-archs --mtp -o %s writes it)\n", file, dir.string().c_str());
            ++n_fail;
            continue;
        }
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mtp = true;
        llama_model * model = llama_model_load_from_file(path.c_str(), mp);
        if (!model) {
            std::fprintf(stderr, "FAIL %s: does not load\n", file);
            ++n_fail;
            continue;
        }
        const int n_tokens = 6;
        const std::vector<int> outputs = { 2, 5 };
        const size_t n_state = (size_t) llama_model_n_embd_out(model);
        int64_t n_all = 0, n_masked = 0;
        const std::vector<float> all    = nextn_rows(model, false, outputs, n_tokens, &n_all);
        const std::vector<float> masked = nextn_rows(model, true,  outputs, n_tokens, &n_masked);
        bool ok = n_all == n_tokens && n_masked == (int64_t) outputs.size();
        double worst = 0.0, sep = 1e30;
        for (size_t k = 0; ok && k < outputs.size(); ++k) {
            const float * want = all.data() + outputs[k]*n_state;
            worst = std::max(worst, rel_diff(masked.data() + k*n_state, want, n_state));
            // the first rows must differ from the output rows, or the check could not see a graph that publishes them
            sep = std::min(sep, rel_diff(all.data() + k*n_state, want, n_state));
        }
        ok = ok && worst <= 1e-5 && sep > 1e-2;
        std::printf("%s %s: masked h_nextn rows vs unmasked output rows %.3g (bound 1e-5), first rows vs output rows "
                    "%.3g (must exceed 1e-2), %lld x %zu\n", ok ? "ok  " : "FAIL", file, worst, sep,
                    (long long) n_masked, n_state);
        n_fail += !ok;
        llama_model_free(model);
    }
    llama_backend_free();
    if (n_fail) {
        std::fprintf(stderr, "%d model(s) failed\n", n_fail);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}

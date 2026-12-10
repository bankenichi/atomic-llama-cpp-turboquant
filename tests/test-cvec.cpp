// Control vector modes (llama_set_adapter_cvec_ext, llama_set_adapter_cvec_seq) on synthetic models, on the CPU.
//
// Models from test-llama-archs with a fixed seed and 4 layers (the cvec-models fixture, tests/CMakeLists.txt): llama
// (one residual stream per token) and qwen4exp (four hyper-connection streams per token, the vector after each layer's
// second hc combine). Random directions with norms between 0.5 and 2, on layers 1 .. n_layer - 1 (one check on a
// shorter range). With the last token as the only output, layers 1-2 read the per-token mask and the cropped last
// layer its output rows in the same graph.
//
//   (a) add mode through the per-token mask (every sequence on) gives the stock add mode's logits bit for bit: the
//       stock control vector is unchanged by the projection mode and the per-request switch
//   (b) a sequence switched off gives the logits of a context without a vector bit for bit, in add and project mode
//   (c) project mode: every residual row after a steered layer equals pre - |d| (pre . v) v (v = d / |d|) against a
//       double reference computed from the captured pre-vector rows (relative 2e-5 of the row); layers outside the
//       range are untouched
//   (d) project mode with the mask (sequence on) equals project mode without it bit for bit, with every token as an
//       output and with the last token only (the cropped last layer: the mask's output rows)
//   (e) two sequences in one batch, one on and one off: each follows its own setting (asserted: within 1 % of the
//       distance between the two settings' logits; the distances are printed)

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "  FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static bool silent_progress(float, void *) { return true; }

static void log_quiet(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

// the residual rows before and after the vector, per layer, by tensor name
struct capture {
    bool        active = false;
    std::string pre_prefix;  // "ffn_out-" (llama) or "hc_combine-" (qwen4exp: the second combine of the layer is the last one)
    std::string post_prefix; // "l_out-" or "l_last-"
    std::map<int, std::vector<float>> pre, post;
};

static bool capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    capture * cap = (capture *) user_data;
    const char * name = ggml_get_name(t);
    const bool is_pre  = strncmp(name, cap->pre_prefix.c_str(),  cap->pre_prefix.size())  == 0;
    const bool is_post = strncmp(name, cap->post_prefix.c_str(), cap->post_prefix.size()) == 0;
    const bool want = cap->active && t->type == GGML_TYPE_F32 && (is_pre || is_post);
    if (ask) {
        return want;
    }
    if (want) {
        const int il = atoi(name + (is_pre ? cap->pre_prefix.size() : cap->post_prefix.size()));
        std::vector<float> buf(ggml_nelements(t));
        if (ggml_is_contiguous(t)) {
            ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        } else {
            // a non-contiguous view: copy row by row (rows of ne[0] along dims 1..3)
            const int64_t ne0 = t->ne[0];
            size_t k = 0;
            for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
                for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                        ggml_backend_tensor_get(t, buf.data() + k, i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3], ne0*sizeof(float));
                        k += ne0;
                    }
                }
            }
        }
        (is_pre ? cap->pre : cap->post)[il] = std::move(buf);
    }
    return true;
}

struct run_out {
    std::vector<float> logits; // [n_out_rows][n_vocab]
};

// decode tokens in one batch; seqs[i] is the sequence of token i (positions count per sequence); outputs: all or last
// of each sequence
static run_out run(llama_context * ctx, const std::vector<llama_token> & tokens, const std::vector<llama_seq_id> & seqs, bool all_outputs) {
    llama_memory_clear(llama_get_memory(ctx), true);

    const int n = (int) tokens.size();
    llama_batch batch = llama_batch_init(n, 0, 1);
    std::map<llama_seq_id, int> pos;
    std::map<llama_seq_id, int> last;
    for (int i = 0; i < n; ++i) {
        last[seqs[i]] = i;
    }
    for (int i = 0; i < n; ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = pos[seqs[i]]++;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seqs[i];
        batch.logits[i]    = all_outputs || last[seqs[i]] == i;
    }
    batch.n_tokens = n;

    run_out out;
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "  decode failed\n");
        g_fail++;
        llama_batch_free(batch);
        return out;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    for (int i = 0; i < n; ++i) {
        if (batch.logits[i]) {
            const float * l = llama_get_logits_ith(ctx, i);
            out.logits.insert(out.logits.end(), l, l + n_vocab);
        }
    }
    llama_batch_free(batch);
    return out;
}

static bool bit_equal(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && !a.empty() && memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) {
        return INFINITY;
    }
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, (double) std::fabs(a[i] - b[i]));
    }
    return m;
}

// (c): post = pre - |d| (pre . v) v per row of n_embd, for every steered layer; the others untouched
static void check_projection(const char * what, const capture & cap, const std::vector<float> & dirs, int n_embd,
                             int il_start, int il_end, int n_layer) {
    int n_checked = 0;
    double worst = 0.0;
    for (int il = 1; il < n_layer; ++il) {
        auto it_post = cap.post.find(il);
        auto it_pre  = cap.pre.find(il);
        if (it_post == cap.post.end()) {
            CHECK(false, "%s: layer %d: no residual captured after the vector", what, il);
            continue;
        }
        const bool steered = il >= il_start && il <= il_end;
        if (it_pre == cap.pre.end()) {
            // nothing between the two names: the layer has no vector op, so its output is its pre-vector rows
            CHECK(!steered, "%s: layer %d is in the range but no vector op ran", what, il);
            continue;
        }
        if (!steered) {
            // without a vector op the output tensor takes the post name, and on qwen4exp the pre name is then the
            // layer's first (attention) combine: the untouched layers are checked against a run without a vector
            continue;
        }
        const auto & pre  = it_pre->second;
        const auto & post = it_post->second;
        if (pre.size() != post.size() || pre.size() % n_embd != 0) {
            CHECK(false, "%s: layer %d: shapes differ (%zu, %zu)", what, il, pre.size(), post.size());
            continue;
        }
        const float * d = dirs.data() + (size_t) (il - 1)*n_embd;
        double nd = 0.0;
        for (int j = 0; j < n_embd; ++j) {
            nd += (double) d[j]*d[j];
        }
        nd = std::sqrt(nd);
        for (size_t r = 0; r < pre.size() / n_embd; ++r) {
            const float * h = pre.data()  + r*n_embd;
            const float * g = post.data() + r*n_embd;
            double dot = 0.0, hn = 0.0;
            for (int j = 0; j < n_embd; ++j) {
                dot += (double) h[j]*d[j]/nd;
                hn  += (double) h[j]*h[j];
            }
            hn = std::sqrt(hn);
            double err = 0.0;
            for (int j = 0; j < n_embd; ++j) {
                const double ref = h[j] - nd*dot*(d[j]/nd);
                err = std::max(err, std::fabs(ref - g[j]));
            }
            const double rel = err / std::max(hn, 1e-12);
            worst = std::max(worst, rel);
            CHECK(rel <= 2e-5, "%s: layer %d row %zu: %.3e from the double reference (row norm %.3e)", what, il, r, rel, hn);
        }
        n_checked++;
    }
    printf("  (c) %s: %d layers checked, worst relative error %.2e\n", what, n_checked, worst);
}

static void run_model(const std::string & path, const char * label, bool hc) {
    printf("%s\n", label);

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[2] = { cpu, nullptr };
    mp.devices           = devs;
    mp.progress_callback = silent_progress;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) {
        CHECK(false, "cannot load %s", path.c_str());
        return;
    }

    const int n_embd  = llama_model_n_embd(model);
    const int n_layer = llama_model_n_layer(model);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    capture cap;
    cap.pre_prefix  = hc ? "hc_combine-" : "ffn_out-";
    cap.post_prefix = hc ? "l_last-"     : "l_out-";

    auto make_ctx = [&]() {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 256;
        cp.n_batch         = 64;
        cp.n_ubatch        = 64;
        cp.n_seq_max       = 2;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        cp.cb_eval           = capture_cb;
        cp.cb_eval_user_data = &cap;
        return llama_init_from_model(model, cp);
    };

    // tokens and directions
    std::mt19937 rng(1234);
    std::vector<llama_token> tokens(24);
    for (auto & t : tokens) {
        t = (llama_token) (rng() % (uint32_t) n_vocab);
    }
    const std::vector<llama_seq_id> seq0(tokens.size(), 0);

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.5f, 2.0f);
    std::vector<float> dirs((size_t) (n_layer - 1)*n_embd);
    for (int l = 0; l < n_layer - 1; ++l) {
        float * d = dirs.data() + (size_t) l*n_embd;
        double n2 = 0.0;
        for (int j = 0; j < n_embd; ++j) {
            d[j] = nd(rng);
            n2 += (double) d[j]*d[j];
        }
        const float s = ud(rng) / (float) std::sqrt(n2);
        for (int j = 0; j < n_embd; ++j) {
            d[j] *= s;
        }
    }

    // context 1: none, stock add, add with the mask, project with the mask, switched off
    llama_context * ctx = make_ctx();
    if (!ctx) {
        CHECK(false, "cannot create a context");
        llama_model_free(model);
        return;
    }

    const run_out none     = run(ctx, tokens, seq0, true);
    const run_out none_end = run(ctx, tokens, seq0, false);

    CHECK(llama_set_adapter_cvec(ctx, dirs.data(), dirs.size(), n_embd, 1, n_layer - 1) == 0, "stock add vector refused");
    const run_out add_stock = run(ctx, tokens, seq0, true);
    CHECK(max_abs_diff(add_stock.logits, none.logits) > 1e-3, "the add vector does not move the logits (%.3e)", max_abs_diff(add_stock.logits, none.logits));

    llama_set_adapter_cvec_seq(ctx, 0, true);
    const run_out add_mask = run(ctx, tokens, seq0, true);
    CHECK(bit_equal(add_mask.logits, add_stock.logits), "(a) add mode with the mask differs from the stock add mode (max %.3e)",
          max_abs_diff(add_mask.logits, add_stock.logits));
    printf("  (a) add mode with the mask: %s\n", bit_equal(add_mask.logits, add_stock.logits) ? "bit-identical to the stock add mode" : "DIFFERS");

    llama_set_adapter_cvec_seq(ctx, 0, false);
    const run_out add_off = run(ctx, tokens, seq0, true);
    CHECK(bit_equal(add_off.logits, none.logits), "(b) add mode switched off differs from no vector (max %.3e)", max_abs_diff(add_off.logits, none.logits));
    llama_set_adapter_cvec_seq(ctx, 0, true);

    CHECK(llama_set_adapter_cvec_ext(ctx, dirs.data(), dirs.size(), n_embd, 1, n_layer - 1, LLAMA_CVEC_MODE_PROJECT) == 0, "project vector refused");
    cap.active = true;
    cap.pre.clear();
    cap.post.clear();
    const run_out proj_mask = run(ctx, tokens, seq0, true);
    cap.active = false;
    check_projection("project, mask on", cap, dirs, n_embd, 1, n_layer - 1, n_layer);
    CHECK(max_abs_diff(proj_mask.logits, none.logits) > 1e-3, "the projection does not move the logits");
    const run_out proj_mask_end = run(ctx, tokens, seq0, false);

    llama_set_adapter_cvec_seq(ctx, 0, false);
    const run_out proj_off     = run(ctx, tokens, seq0, true);
    const run_out proj_off_end = run(ctx, tokens, seq0, false);
    CHECK(bit_equal(proj_off.logits, none.logits), "(b) project mode switched off differs from no vector (max %.3e)", max_abs_diff(proj_off.logits, none.logits));
    CHECK(bit_equal(proj_off_end.logits, none_end.logits), "(b) project mode switched off, last output only, differs from no vector");
    printf("  (b) switched off: %s\n", bit_equal(proj_off.logits, none.logits) && bit_equal(add_off.logits, none.logits) ? "bit-identical to no vector (add and project)" : "DIFFERS");

    // (e): seq 0 on, seq 1 off, the same tokens in one batch
    llama_set_adapter_cvec_seq(ctx, 0, true);
    llama_set_adapter_cvec_seq(ctx, 1, false);
    {
        std::vector<llama_token> both = tokens;
        both.insert(both.end(), tokens.begin(), tokens.end());
        std::vector<llama_seq_id> seqs(tokens.size(), 0);
        seqs.insert(seqs.end(), tokens.size(), 1);
        const run_out mixed = run(ctx, both, seqs, false);
        if (mixed.logits.size() == 2*(size_t) n_vocab) {
            const std::vector<float> m0(mixed.logits.begin(), mixed.logits.begin() + n_vocab);
            const std::vector<float> m1(mixed.logits.begin() + n_vocab, mixed.logits.end());
            const double sep = max_abs_diff(proj_mask_end.logits, none_end.logits);
            const double e0  = max_abs_diff(m0, proj_mask_end.logits);
            const double e1  = max_abs_diff(m1, none_end.logits);
            printf("  (e) one batch, seq 0 on / seq 1 off: %.2e / %.2e from their single runs, the settings %.2e apart\n", e0, e1, sep);
            CHECK(e0 <= 0.01*sep && e1 <= 0.01*sep, "(e) a mixed batch does not follow each sequence's setting (%.3e, %.3e, apart %.3e)", e0, e1, sep);
        } else {
            CHECK(false, "(e) expected two output rows");
        }
    }
    llama_free(ctx);

    // context 2: project without the mask (never switched): (c) and (d)
    ctx = make_ctx();
    cap.active = true;
    cap.pre.clear();
    cap.post.clear();
    run(ctx, tokens, seq0, true);
    cap.active = false;
    const std::map<int, std::vector<float>> post_none = cap.post;
    CHECK(llama_set_adapter_cvec_ext(ctx, dirs.data(), dirs.size(), n_embd, 1, n_layer - 1, LLAMA_CVEC_MODE_PROJECT) == 0, "project vector refused");
    cap.active = true;
    cap.pre.clear();
    cap.post.clear();
    const run_out proj = run(ctx, tokens, seq0, true);
    cap.active = false;
    check_projection("project, no mask", cap, dirs, n_embd, 1, n_layer - 1, n_layer);
    const run_out proj_end = run(ctx, tokens, seq0, false);
    CHECK(bit_equal(proj.logits, proj_mask.logits), "(d) project mode with the mask differs from without it (max %.3e)", max_abs_diff(proj.logits, proj_mask.logits));
    CHECK(bit_equal(proj_end.logits, proj_mask_end.logits), "(d) project mode with the mask, last output only, differs from without it (max %.3e)",
          max_abs_diff(proj_end.logits, proj_mask_end.logits));
    printf("  (d) project with/without the mask: %s\n",
           bit_equal(proj.logits, proj_mask.logits) && bit_equal(proj_end.logits, proj_mask_end.logits) ? "bit-identical (all outputs and last only)" : "DIFFERS");

    // a shorter range: only layers 2 .. n_layer - 2 are steered
    if (n_layer >= 4) {
        CHECK(llama_set_adapter_cvec_ext(ctx, dirs.data(), dirs.size(), n_embd, 2, n_layer - 2, LLAMA_CVEC_MODE_PROJECT) == 0, "project vector refused");
        cap.active = true;
        cap.pre.clear();
        cap.post.clear();
        run(ctx, tokens, seq0, true);
        cap.active = false;
        check_projection("project, layers 2 .. n-2", cap, dirs, n_embd, 2, n_layer - 2, n_layer);
        // layer 1 is before the range: its output is that of a run without a vector, bit for bit
        const auto a = cap.post.find(1);
        const auto b = post_none.find(1);
        CHECK(a != cap.post.end() && b != post_none.end() && bit_equal(a->second, b->second),
              "project, layers 2 .. n-2: layer 1 (outside the range) differs from a run without a vector");
    }
    llama_free(ctx);
    llama_model_free(model);
}

int main(int argc, char ** argv) {
    std::string dir;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--models") == 0 && i + 1 < argc) {
            dir = argv[++i];
        }
    }
    if (dir.empty()) {
        fprintf(stderr, "usage: %s --models <dir with the generated test models>\n", argv[0]);
        return 1;
    }

    llama_log_set(log_quiet, nullptr);
    llama_backend_init();

    run_model(dir + "/llama-dense.gguf",  "llama (one residual stream)",          false);
    run_model(dir + "/qwen4exp-moe.gguf", "qwen4exp (four hyper-connection streams)", true);

    llama_backend_free();

    if (g_fail) {
        fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}

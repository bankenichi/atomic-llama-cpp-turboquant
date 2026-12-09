// A streamed n-gram table (--lazy-mode stream) against the mapped one: logits and n-gram embeddings bit-identical.
//
//   test-lazy-stream MODEL_DIR [--gpu]
//
// MODEL_DIR holds the random models of test-llama-archs -o, among them qwen4exp-moe.gguf (Flash-Next's architecture,
// whose n-gram embedding table "per_layer_token_embd.weight" is the tensor that is streamed). From it the test writes
// two files into MODEL_DIR/lazy-stream:
//   - qwen4exp-last.gguf: the table moved to the end of the file, so that its last row ends at the end of the file
//     (a read of whole blocks there gets fewer bytes than it asked for);
//   - qwen4exp-iq4nl-00001-of-00002.gguf + -00002-of-00002.gguf: the table quantized to IQ4_NL (36-byte rows, which
//     straddle the 4 KiB read blocks) in a shard of its own, as the published Flash-Next files hold it.
// For each file a prompt runs in several ubatches (the graph and its stage reused across them), then single-token
// decode steps. Reference: the default load (everything mapped) and the table read lazily through the mapping
// (--lazy-mode on). Streamed: with the default row cache, without a cache, with a cache of a few rows (eviction on
// almost every lookup), with 1 and with 16 read threads, and with the other weights mapped. The logits of every step
// and the "ple_embd" tensor of every ubatch must be equal byte for byte to the reference, and the read statistics
// must show the stream at work: rows read from the file, cache hits with a cache, none without, the cache bounded.
//
// --gpu: the same with every layer on the first GPU (the gather from the table or the stage stays on the host).
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static int g_failures = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fprintf(stderr, "\n"); g_failures++; } } while (0)

static const char * TABLE = "per_layer_token_embd.weight";

static bool silent_progress(float, void *) { return true; }

static void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) { setenv(name, value, 1); } else { unsetenv(name); }
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// the variant files

// the table's rows as floats
static std::vector<float> table_floats(const ggml_tensor * t) {
    const int64_t n = ggml_nelements(t);
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), t->data, n*sizeof(float));
    } else {
        const auto * tr = ggml_get_type_traits(t->type);
        if (!tr->to_float) {
            return {};
        }
        tr->to_float(t->data, out.data(), n);
    }
    return out;
}

// copy src into dst_base + ".gguf" with the table last, or into dst_base + "-0000{1,2}-of-00002.gguf" with the table
// alone in the second shard; qtype: the table's type in the copy (GGML_TYPE_COUNT keeps it); negate: the copy's F32
// table is the negated table (the control: the logits must depend on the table, or equal logits would prove nothing)
static bool write_variant(const std::string & src, const std::string & dst_base, ggml_type qtype, bool split, bool negate = false) {
    ggml_context * ctx_data = nullptr;
    gguf_init_params ip = { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_data };
    gguf_context * in = gguf_init_from_file(src.c_str(), ip);
    if (!in) {
        fprintf(stderr, "cannot read %s\n", src.c_str());
        return false;
    }

    ggml_tensor * table = ggml_get_tensor(ctx_data, TABLE);
    if (!table || (negate && table->type != GGML_TYPE_F32)) {
        fprintf(stderr, "%s has no F32 %s\n", src.c_str(), TABLE);
        gguf_free(in);
        ggml_free(ctx_data);
        return false;
    }
    if (negate) {
        float * x = (float *) table->data;
        for (int64_t i = 0; i < ggml_nelements(table); ++i) {
            x[i] = -x[i];
        }
    }

    // the table in its new type
    ggml_context * ctx_q = nullptr;
    ggml_tensor * table_out = table;
    if (qtype != GGML_TYPE_COUNT) {
        const std::vector<float> f = table_floats(table);
        if (f.empty() || table->ne[0] % ggml_blck_size(qtype) != 0) {
            fprintf(stderr, "cannot quantize %s (%s, %" PRId64 " wide) to %s\n", TABLE, ggml_type_name(table->type),
                    table->ne[0], ggml_type_name(qtype));
            gguf_free(in);
            ggml_free(ctx_data);
            return false;
        }
        ggml_init_params cp = { ggml_tensor_overhead() + ggml_row_size(qtype, table->ne[0])*table->ne[1] + 64, nullptr, false };
        ctx_q = ggml_init(cp);
        table_out = ggml_new_tensor_2d(ctx_q, qtype, table->ne[0], table->ne[1]);
        ggml_set_name(table_out, TABLE);
        ggml_quantize_chunk(qtype, f.data(), table_out->data, 0, table->ne[1], table->ne[0], nullptr);
    }

    gguf_context * out1 = gguf_init_empty();
    gguf_set_kv(out1, in);
    for (int64_t i = 0; i < gguf_get_n_tensors(in); ++i) {
        const char * name = gguf_get_tensor_name(in, i);
        if (strcmp(name, TABLE) != 0) {
            gguf_add_tensor(out1, ggml_get_tensor(ctx_data, name));
        }
    }

    bool ok = true;
    if (!split) {
        gguf_add_tensor(out1, table_out);
        ok = gguf_write_to_file(out1, (dst_base + ".gguf").c_str(), false);
    } else {
        const int32_t n_tensors = (int32_t) gguf_get_n_tensors(in);
        gguf_set_val_u16(out1, "split.no", 0);
        gguf_set_val_u16(out1, "split.count", 2);
        gguf_set_val_i32(out1, "split.tensors.count", n_tensors);

        gguf_context * out2 = gguf_init_empty();
        gguf_set_val_u16(out2, "split.no", 1);
        gguf_set_val_u16(out2, "split.count", 2);
        gguf_set_val_i32(out2, "split.tensors.count", n_tensors);
        gguf_add_tensor(out2, table_out);

        ok = gguf_write_to_file(out1, (dst_base + "-00001-of-00002.gguf").c_str(), false) &&
             gguf_write_to_file(out2, (dst_base + "-00002-of-00002.gguf").c_str(), false);
        gguf_free(out2);
    }

    gguf_free(out1);
    gguf_free(in);
    ggml_free(ctx_data);
    if (ctx_q) {
        ggml_free(ctx_q);
    }
    if (!ok) {
        fprintf(stderr, "cannot write %s\n", dst_base.c_str());
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// one run

struct run_cfg {
    const char *    label;
    llama_lazy_mode lazy;
    llama_load_mode load;
    uint64_t        cache;     // bytes
    const char *    n_threads; // LLAMA_LAZY_STREAM_THREADS, nullptr: unset
    const char *    prefetch = nullptr; // LLAMA_LAZY_STREAM_PREFETCH, nullptr: unset (reading ahead on)
};

struct run_result {
    bool                    ok = false;
    std::vector<float>      logits; // every output row of every step
    std::vector<uint8_t>    embd;   // ple_embd of every ubatch
    bool                    streamed = false;
    llama_lazy_stream_stats stats = {};
};

struct capture {
    std::vector<uint8_t> data;
    int n = 0;
};

static bool capture_ple(ggml_tensor * t, bool ask, void * ud) {
    if (strcmp(ggml_get_name(t), "ple_embd") != 0) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    auto * c = (capture *) ud;
    const size_t n = ggml_nbytes(t);
    const size_t off = c->data.size();
    c->data.resize(off + n);
    ggml_backend_tensor_get(t, c->data.data() + off, 0, n);
    c->n++;
    return true;
}

static std::vector<llama_token> prompt_tokens(int n_vocab) {
    // a motif that comes back (its n-gram rows are found in the cache) between varied tokens, and one EOS (id 0 in
    // the generated models), which resets the n-gram window
    std::vector<llama_token> t;
    const int motif[] = { 5, 17, 42, 9 };
    for (int i = 0; i < 44; ++i) {
        if (i % 11 < 4) {
            t.push_back(motif[i % 11] % n_vocab);
        } else if (i == 25) {
            t.push_back(0);
        } else {
            t.push_back((7*i + 3) % n_vocab);
        }
    }
    return t;
}

static bool decode(llama_context * ctx, const std::vector<llama_token> & toks, int pos0, int n_vocab, std::vector<float> & logits) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i]     = toks[i];
        b.pos[i]       = pos0 + (llama_pos) i;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = 0;
        b.logits[i]    = 1;
    }
    b.n_tokens = (int32_t) toks.size();
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    if (rc != 0) {
        return false;
    }
    for (size_t i = 0; i < toks.size(); ++i) {
        const float * l = llama_get_logits_ith(ctx, (int32_t) i);
        logits.insert(logits.end(), l, l + n_vocab);
    }
    return true;
}

static const llama_token STEPS[] = { 5, 17, 42, 9, 5, 17, 3, 0, 11, 5 };
static const int N_STEPS = (int) (sizeof(STEPS)/sizeof(STEPS[0]));

// the prompt in three ubatches, then the decode steps, in a fresh context; cap: copy the n-gram embeddings
static bool decode_all(llama_model * model, capture * cap, std::vector<float> & logits, int * n_reused) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 128;
    cp.n_batch         = 64;
    cp.n_ubatch        = 16; // the 44-token prompt in three ubatches
    cp.n_seq_max       = 1;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    if (cap) {
        cp.cb_eval           = capture_ple;
        cp.cb_eval_user_data = cap;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        return false;
    }
    logits.clear();
    bool ok = decode(ctx, prompt_tokens(n_vocab), 0, n_vocab, logits);
    int pos = (int) prompt_tokens(n_vocab).size();
    for (llama_token t : STEPS) {
        ok = ok && decode(ctx, { t % n_vocab }, pos++, n_vocab, logits);
    }
    if (n_reused) {
        *n_reused = llama_perf_context(ctx).n_reused;
    }
    llama_free(ctx);
    return ok;
}

static run_result run(const std::string & path, const run_cfg & cfg, ggml_backend_dev_t dev, bool gpu) {
    run_result res;
    set_env("LLAMA_LAZY_STREAM_THREADS", cfg.n_threads);
    set_env("LLAMA_LAZY_STREAM_PREFETCH", cfg.prefetch);

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mp.devices           = devs;
    mp.n_gpu_layers      = gpu ? 999 : 0;
    mp.lazy_mode         = cfg.lazy;
    mp.load_mode         = cfg.load;
    mp.lazy_cache_size   = cfg.cache;
    mp.progress_callback = silent_progress;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    set_env("LLAMA_LAZY_STREAM_THREADS", nullptr);
    set_env("LLAMA_LAZY_STREAM_PREFETCH", nullptr);
    if (!model) {
        fprintf(stderr, "%s: cannot load %s\n", cfg.label, path.c_str());
        return res;
    }
    // plain (logits), then with the callback that copies the n-gram embeddings (it splits the graph there)
    int n_reused = 0;
    bool ok = decode_all(model, nullptr, res.logits, &n_reused);
    capture cap;
    std::vector<float> logits_cb;
    ok = ok && decode_all(model, &cap, logits_cb, nullptr);
    if (!ok) {
        fprintf(stderr, "%s: decode failed\n", cfg.label);
        llama_model_free(model);
        return res;
    }
    res.embd = std::move(cap.data);
    CHECK(cap.n == 3 + N_STEPS, "%s: ple_embd seen in %d ubatches, expected %d", cfg.label, cap.n, 3 + N_STEPS);
    // the decode steps have one shape, so their graph is reused (with its stage, when the table is streamed)
    CHECK(n_reused >= N_STEPS - 2, "%s: the graph was reused %d times in %d decode steps", cfg.label, n_reused, N_STEPS);

    if (cfg.lazy == LLAMA_LAZY_MODE_STREAM) {
        // two contexts decoding at once share the model's stream
        std::vector<float> l1, l2;
        bool ok1 = false, ok2 = false;
        std::thread t1([&] { ok1 = decode_all(model, nullptr, l1, nullptr); });
        std::thread t2([&] { ok2 = decode_all(model, nullptr, l2, nullptr); });
        t1.join();
        t2.join();
        CHECK(ok1 && ok2 && l1 == res.logits && l2 == res.logits,
              "%s: two contexts decoding at once do not reproduce the logits", cfg.label);
    }

    res.streamed = llama_model_lazy_stream_stats(model, &res.stats);
    llama_model_free(model);
    res.ok = true;
    return res;
}

// the memory-fit pass loads without allocations: the table is streamed (the same graphs) but no stream is opened,
// and a context must still be created (its graphs reserved with the stage)
static void fit_pass_check(const std::string & path, ggml_backend_dev_t dev, bool gpu) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mp.devices           = devs;
    mp.n_gpu_layers      = gpu ? 999 : 0;
    mp.lazy_mode         = LLAMA_LAZY_MODE_STREAM;
    mp.no_alloc          = true;
    mp.progress_callback = silent_progress;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(model != nullptr, "memory-fit pass: the model does not load without allocations");
    if (!model) {
        return;
    }
    llama_lazy_stream_stats st = {};
    const bool streamed = llama_model_lazy_stream_stats(model, &st);
    CHECK(streamed && st.n_tensors == 1 && st.n_capacity == 0 && st.n_lookups == 0,
          "memory-fit pass: expected one streamed tensor without a stream");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx    = 128;
    cp.n_batch  = 64;
    cp.n_ubatch = 16;
    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx != nullptr, "memory-fit pass: no context without allocations");
    if (ctx) {
        llama_free(ctx);
    }
    llama_model_free(model);
    printf("  %-34s %s\n", "memory-fit pass (no allocations)", streamed && ctx ? "loads, context reserved" : "FAILED");
}

static void run_file(const std::string & path, const char * what, ggml_backend_dev_t dev, bool gpu) {
    printf("%s (%s)\n", what, gpu ? "GPU" : "CPU");

    const run_cfg ref_cfg  = { "mapped (default load)", LLAMA_LAZY_MODE_AUTO, LLAMA_LOAD_MODE_AUTO, 0, nullptr };
    const run_result ref = run(path, ref_cfg, dev, gpu);
    CHECK(ref.ok, "%s: the reference run failed", what);
    if (!ref.ok) {
        return;
    }
    CHECK(!ref.streamed, "%s: the default load streams the table", what);
    CHECK(!ref.logits.empty() && !ref.embd.empty(), "%s: the reference has no logits or no embeddings", what);

    const run_cfg cfgs[] = {
        { "lazily mapped (--lazy-mode on)",    LLAMA_LAZY_MODE_ON,     LLAMA_LOAD_MODE_AUTO, 0,                  nullptr },
        { "streamed, default cache",           LLAMA_LAZY_MODE_STREAM, LLAMA_LOAD_MODE_AUTO, 256ull*1024*1024,   nullptr },
        { "streamed, no cache, 1 thread",      LLAMA_LAZY_MODE_STREAM, LLAMA_LOAD_MODE_AUTO, 0,                  "1"     },
        { "streamed, cache of a few rows",     LLAMA_LAZY_MODE_STREAM, LLAMA_LOAD_MODE_NONE, 400,                "16"    },
        { "streamed, other weights mapped",    LLAMA_LAZY_MODE_STREAM, LLAMA_LOAD_MODE_MMAP, 256ull*1024*1024,   "3"     },
        { "streamed, no reading ahead",        LLAMA_LAZY_MODE_STREAM, LLAMA_LOAD_MODE_AUTO, 256ull*1024*1024,   nullptr, "0" },
    };

    // the rows read on demand, with and without reading the prompt's next ubatch ahead (default cache)
    llama_lazy_stream_stats with_ahead = {}, without_ahead = {};
    bool have_with = false, have_without = false;

    for (const auto & cfg : cfgs) {
        const run_result r = run(path, cfg, dev, gpu);
        CHECK(r.ok, "%s: %s: the run failed", what, cfg.label);
        if (!r.ok) {
            continue;
        }
        const bool same_logits = r.logits.size() == ref.logits.size() &&
                                 memcmp(r.logits.data(), ref.logits.data(), ref.logits.size()*sizeof(float)) == 0;
        const bool same_embd   = r.embd.size() == ref.embd.size() &&
                                 memcmp(r.embd.data(), ref.embd.data(), ref.embd.size()) == 0;
        CHECK(same_logits, "%s: %s: the logits differ from the mapped table's", what, cfg.label);
        CHECK(same_embd,   "%s: %s: the n-gram embeddings differ from the mapped table's", what, cfg.label);

        const auto & s = r.stats;
        const bool stream = cfg.lazy == LLAMA_LAZY_MODE_STREAM;
        CHECK(r.streamed == stream, "%s: %s: streamed %d, expected %d", what, cfg.label, r.streamed, stream);
        if (stream) {
            CHECK(s.n_tensors == 1, "%s: %s: %u streamed tensors, expected 1", what, cfg.label, s.n_tensors);
            CHECK(s.n_lookups > 0 && s.n_misses > 0 && s.n_reads > 0 && s.n_bytes >= s.n_reads*4096,
                  "%s: %s: nothing read from the file (%llu lookups, %llu misses, %llu reads, %llu bytes)", what, cfg.label,
                  (unsigned long long) s.n_lookups, (unsigned long long) s.n_misses, (unsigned long long) s.n_reads,
                  (unsigned long long) s.n_bytes);
            CHECK(s.n_hits + s.n_misses == s.n_lookups, "%s: %s: hits + misses != lookups", what, cfg.label);
            CHECK(s.n_cached <= s.n_capacity, "%s: %s: the cache holds %llu rows, more than its %llu", what, cfg.label,
                  (unsigned long long) s.n_cached, (unsigned long long) s.n_capacity);
            if (cfg.cache == 0) {
                CHECK(s.n_hits == 0 && s.n_capacity == 0, "%s: %s: cache hits without a cache", what, cfg.label);
                CHECK(s.n_prefetch_rows == 0, "%s: %s: rows read ahead without a cache", what, cfg.label);
            } else if (cfg.cache >= 1024*1024) {
                CHECK(s.n_hits > 0, "%s: %s: no cache hits", what, cfg.label);
                // the prompt's second and third ubatches are read ahead, unless switched off
                const bool ahead = cfg.prefetch == nullptr;
                CHECK(ahead ? s.n_prefetch_rows > 0 : s.n_prefetch_rows == 0,
                      "%s: %s: %llu rows read ahead", what, cfg.label, (unsigned long long) s.n_prefetch_rows);
                if (cfg.load == LLAMA_LOAD_MODE_AUTO) {
                    (ahead ? with_ahead : without_ahead) = s;
                    (ahead ? have_with : have_without) = true;
                }
            } else {
                CHECK(s.n_capacity > 0 && s.n_capacity < 8, "%s: %s: a cache of %llu rows, expected a few", what,
                      cfg.label, (unsigned long long) s.n_capacity);
            }
        }
        printf("  %-34s logits %s, embeddings %s", cfg.label, same_logits ? "equal" : "DIFFER", same_embd ? "equal" : "DIFFER");
        if (stream) {
            printf("; %llu lookups, %llu hits, %llu rows in %llu reads (%llu bytes), %llu rows read ahead, cache %llu of "
                   "%llu rows", (unsigned long long) s.n_lookups, (unsigned long long) s.n_hits,
                   (unsigned long long) s.n_misses, (unsigned long long) s.n_reads, (unsigned long long) s.n_bytes,
                   (unsigned long long) s.n_prefetch_rows, (unsigned long long) s.n_cached,
                   (unsigned long long) s.n_capacity);
        }
        printf("\n");
    }

    // the cache holds every row here, so each distinct row is read once: on demand, or ahead. The rows read ahead
    // were all needed (the prediction of the next ubatch's rows is exact for a text prompt) iff the two runs read the
    // same number of rows in all; reading ahead moved them off the critical path
    if (have_with && have_without) {
        CHECK(with_ahead.n_misses + with_ahead.n_prefetch_rows == without_ahead.n_misses,
              "%s: rows read on demand + ahead %llu + %llu, without reading ahead %llu", what,
              (unsigned long long) with_ahead.n_misses, (unsigned long long) with_ahead.n_prefetch_rows,
              (unsigned long long) without_ahead.n_misses);
        CHECK(with_ahead.n_misses < without_ahead.n_misses, "%s: reading ahead saved no read on demand", what);
        printf("  %-34s %llu of %llu rows read ahead of their ubatch, all of them used\n", "reading ahead",
               (unsigned long long) with_ahead.n_prefetch_rows, (unsigned long long) without_ahead.n_misses);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL_DIR [--gpu]\n", argv[0]);
        return 1;
    }
    const fs::path dir = argv[1];
    const bool gpu = argc > 2 && strcmp(argv[2], "--gpu") == 0;

    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR || getenv("TEST_LAZY_STREAM_VERBOSE")) {
            fputs(text, stderr);
        }
    }, nullptr);

    ggml_backend_dev_t dev = ggml_backend_dev_by_type(gpu ? GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) {
        fprintf(stderr, "no %s device\n", gpu ? "GPU" : "CPU");
        return 1;
    }

    const fs::path src = dir / "qwen4exp-moe.gguf";
    if (!fs::exists(src)) {
        fprintf(stderr, "%s not found (generate it with test-llama-archs -o)\n", src.string().c_str());
        return 1;
    }
    const fs::path out = dir / "lazy-stream";
    fs::create_directories(out);
    const std::string last    = (out / "qwen4exp-last").string();
    const std::string iq4nl   = (out / "qwen4exp-iq4nl").string();
    const std::string negated = (out / "qwen4exp-negated").string();
    if (!write_variant(src.string(), last, GGML_TYPE_COUNT, false) ||
        !write_variant(src.string(), iq4nl, GGML_TYPE_IQ4_NL, true) ||
        !write_variant(src.string(), negated, GGML_TYPE_COUNT, false, true)) {
        return 1;
    }

    // the control: with the table negated, the logits and the embeddings must change
    {
        const run_cfg cfg = { "mapped (default load)", LLAMA_LAZY_MODE_AUTO, LLAMA_LOAD_MODE_AUTO, 0, nullptr };
        const run_result a = run(last + ".gguf", cfg, dev, gpu);
        const run_result b = run(negated + ".gguf", cfg, dev, gpu);
        const bool differ = a.ok && b.ok && a.logits.size() == b.logits.size() &&
                            memcmp(a.logits.data(), b.logits.data(), a.logits.size()*sizeof(float)) != 0 &&
                            a.embd.size() == b.embd.size() && memcmp(a.embd.data(), b.embd.data(), a.embd.size()) != 0;
        CHECK(differ, "the control: negating the table changes neither the logits nor the embeddings");
        printf("control (%s): the negated table changes the logits and the embeddings: %s\n", gpu ? "GPU" : "CPU",
               differ ? "yes" : "NO");
    }

    run_file(last + ".gguf", "F32 table at the end of the file", dev, gpu);
    run_file(iq4nl + "-00001-of-00002.gguf", "IQ4_NL table in a shard of its own", dev, gpu);
    fit_pass_check(iq4nl + "-00001-of-00002.gguf", dev, gpu);

    llama_backend_free();

    if (g_failures) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("OK\n");
    return 0;
}

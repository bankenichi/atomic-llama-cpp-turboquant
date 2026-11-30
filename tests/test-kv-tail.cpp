// Exact KV tail (--kv-tail / --kv-head, docs/development/kv-exact-tail.md) on synthetic models, on the CPU.
//
// Models from the generate-models fixture: llama (plain KV cache), qwen35 (hybrid: recurrent + attention) and qwen4exp
// (hybrid-idx: recurrent + attention + indexer, QSA block-sparse attention).
//
//   (a) a tail at least as long as the context: every logit bit-identical to an F16 cache
//   (b) --kv-tail 0: bit-identical to the plain quantized cache
//   (c) a short tail: the logits of each token equal those of a reference context with an F16 cache whose rows older
//       than the window (and not head rows) hold their quantized values and the others their exact values. The
//       reference state is built here from the tail context's own state (its quantized rows, its exact rows and, for
//       the hybrid models, its recurrent state and indexer keys), loaded into an F16 context and the token decoded
//       there. With q4_0 the CPU reads the quantized rows against Q in q8_0 and the reference reads their F16 values
//       against Q in F32; on these models that and the order of the sums stay between 2e-7 and 2e-5, while a window
//       one position longer moves the logits 8 to 130 times further (an off-by-one window: about 1x): required, 5x.
//   (d) state save and restore with the tail round-trips bit for bit; a state written without a tail still loads
//       into a tail context, and a tail state into a context without one
//   (e) (c) still holds after a rollback inside the tail, a context shift and the removal of a second sequence
//   (f) the tail size matches the formula of the design note (default and explicit rollback reserve)
//   (g) rows inside the window without an exact copy are counted by the cache: none after a rollback within the
//       reserve, the expected rows after a deeper one (the same number the reference state finds), read quantized
// plus: the configurations the first version refuses (no flash attention, F16 K and V, --split-mode tensor) fail at
// context creation, and with turbo caches (stored rotated, so not bit-identical) a tail covering the context stays
// close to an F16 cache.
//
// --gpu: instead of the above, the same contexts with every layer on the first GPU against the CPU (the backend that the
// checks above verify): with the tail GPU and CPU must agree about as well as they do without it, and the tail must
// move the GPU logits more than that.
//
// --k-sensitive: for models generated with larger weights (the fixture's 0.1 standard deviation gives nearly uniform
// attention, where K hardly changes the logits): (a), the turbo check (the exact K rows must be in the rotated basis
// of the quantized ones) and the first (c) check, with relative criteria only - the CPU reads quantized K against a
// q8_0 Q, which with larger weights moves the logits by about 1e-3 against the F16 reference.

#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"

#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
static bool g_k_sensitive = false;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "  FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static bool silent_progress(float, void *) { return true; }

static void log_quiet(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN && getenv("KV_TAIL_TEST_VERBOSE")) {
        fputs(text, stderr);
    }
}

struct ctx_opts {
    ggml_type type_k   = GGML_TYPE_F16;
    ggml_type type_v   = GGML_TYPE_F16;
    int32_t   kv_tail  = 0;
    int32_t   kv_head  = 0;
    int32_t   kv_tail_reserve = -1;
    uint32_t  n_ctx    = 256;
    uint32_t  n_ubatch = 16;
    uint32_t  n_seq    = 1;
    bool      fa       = true;
};

static llama_context * make_ctx(llama_model * model, const ctx_opts & o) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = o.n_ctx;
    cp.n_batch         = 256;
    cp.n_ubatch        = o.n_ubatch;
    cp.n_seq_max       = o.n_seq;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.type_k          = o.type_k;
    cp.type_v          = o.type_v;
    cp.kv_tail         = o.kv_tail;
    cp.kv_head         = o.kv_head;
    cp.kv_tail_reserve = o.kv_tail_reserve;
    cp.flash_attn_type = o.fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.kv_unified      = true;
    return llama_init_from_model(model, cp);
}

// decode tokens [i0, i1) of `toks` at positions starting at pos0 for seq, in batches of n_batch; returns the logits of
// every token
static bool decode(llama_context * ctx, const std::vector<llama_token> & toks, size_t i0, size_t i1, llama_pos pos0,
        llama_seq_id seq, size_t n_batch, std::vector<std::vector<float>> * out) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    for (size_t b = i0; b < i1; b += n_batch) {
        const size_t n = std::min(n_batch, i1 - b);
        llama_batch batch = llama_batch_init((int32_t) n, 0, 1);
        for (size_t i = 0; i < n; ++i) {
            batch.token[i]     = toks[b + i];
            batch.pos[i]       = pos0 + (llama_pos) (b - i0 + i);
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = seq;
            batch.logits[i]    = 1;
        }
        batch.n_tokens = (int32_t) n;
        const int ret = llama_decode(ctx, batch);
        if (ret != 0) {
            llama_batch_free(batch);
            return false;
        }
        if (out) {
            for (size_t i = 0; i < n; ++i) {
                const float * l = llama_get_logits_ith(ctx, (int32_t) i);
                out->emplace_back(l, l + n_vocab);
            }
        }
        llama_batch_free(batch);
    }
    return true;
}

static double max_rel_diff(const std::vector<std::vector<float>> & a, const std::vector<std::vector<float>> & b) {
    if (a.size() != b.size()) {
        return INFINITY;
    }
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t j = 0; j < a[i].size(); ++j) {
            num = std::max(num, std::fabs((double) a[i][j] - b[i][j]));
            den = std::max(den, std::fabs((double) b[i][j]));
        }
    }
    return den > 0 ? num/den : num;
}

static bool bit_equal(const std::vector<std::vector<float>> & a, const std::vector<std::vector<float>> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size() || memcmp(a[i].data(), b[i].data(), a[i].size()*sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

static std::vector<uint8_t> get_seq_state(llama_context * ctx, llama_seq_id seq) {
    std::vector<uint8_t> buf(llama_state_seq_get_size(ctx, seq));
    const size_t n = llama_state_seq_get_data(ctx, buf.data(), buf.size(), seq);
    buf.resize(n);
    return buf;
}

//
// reference state for (c): the attention section of a sequence state, rewritten for an F16 cache without a tail
//

struct reader {
    const std::vector<uint8_t> & b;
    size_t off = 0;
    bool ok = true;
    explicit reader(const std::vector<uint8_t> & b) : b(b) {}
    template <typename T> T get() {
        T v{};
        if (off + sizeof(T) > b.size()) { ok = false; return v; }
        memcpy(&v, b.data() + off, sizeof(T));
        off += sizeof(T);
        return v;
    }
    const uint8_t * bytes(size_t n) {
        if (off + n > b.size()) { ok = false; return nullptr; }
        const uint8_t * p = b.data() + off;
        off += n;
        return p;
    }
};

template <typename T> static void put(std::vector<uint8_t> & o, T v) {
    const uint8_t * p = (const uint8_t *) &v;
    o.insert(o.end(), p, p + sizeof(T));
}

static const uint32_t STATE_HAS_TAIL = 1u << 8;

// rule: is the row at position pos read exact by a query at p_q
struct tail_rule {
    llama_pos p_q;
    int32_t   n_tail;
    int32_t   n_head;
    bool exact(llama_pos pos) const { return pos < n_head || p_q - pos < n_tail; }
};

// returns an empty vector on a parse error
static std::vector<uint8_t> make_ref_state(const std::vector<uint8_t> & in, const tail_rule & rule, int * n_missing) {
    reader r(in);
    std::vector<uint8_t> out;

    // the sequence state header: magic and source sequence id
    const uint32_t magic  = r.get<uint32_t>();
    const int32_t  seq_id = r.get<int32_t>();
    put(out, magic);
    put(out, seq_id);

    const uint32_t n_stream = r.get<uint32_t>();
    put(out, n_stream);
    for (uint32_t s = 0; s < n_stream && r.ok; ++s) {
        const uint32_t cell_count = r.get<uint32_t>();
        put(out, cell_count);
        if (cell_count == 0) {
            continue;
        }

        // meta: pos, n_seq_id (1 for a sequence state), [ext of 12 bytes], seq_id - find the ext size from the layout
        size_t ext = SIZE_MAX;
        for (size_t e : { (size_t) 0, (size_t) 12 }) {
            const size_t stride = 4 + 4 + e + 4;
            const size_t end    = r.off + cell_count*stride;
            if (end + 16 > in.size()) {
                continue;
            }
            bool good = true;
            for (uint32_t i = 0; i < cell_count && good; ++i) {
                uint32_t n_seq_id;
                memcpy(&n_seq_id, in.data() + r.off + i*stride + 4, 4);
                good = n_seq_id == 1;
            }
            uint32_t word;
            memcpy(&word, in.data() + end, 4);
            good = good && (word == 0 || word == STATE_HAS_TAIL);
            if (good) {
                ext = e;
                break;
            }
        }
        if (ext == SIZE_MAX) {
            { if (getenv("KV_TAIL_TEST_VERBOSE")) fprintf(stderr, "make_ref_state: parse error at line %d, offset %zu of %zu\n", __LINE__, r.off, in.size()); return {}; }
        }
        const size_t stride = 4 + 4 + ext + 4;
        std::vector<llama_pos> pos(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            memcpy(&pos[i], in.data() + r.off + i*stride, 4);
        }
        const uint8_t * meta = r.bytes(cell_count*stride);
        out.insert(out.end(), meta, meta + cell_count*stride);

        const uint32_t word    = r.get<uint32_t>();
        const uint32_t n_layer = r.get<uint32_t>();
        const uint32_t n_rot_k = r.get<uint32_t>();
        const uint32_t n_rot_v = r.get<uint32_t>();
        if (!r.ok || n_rot_k != 0 || n_rot_v != 0 || (word & 1)) {
            { if (getenv("KV_TAIL_TEST_VERBOSE")) fprintf(stderr, "make_ref_state: parse error at line %d, offset %zu of %zu\n", __LINE__, r.off, in.size()); return {}; }
        }
        put<uint32_t>(out, 0);
        put(out, n_layer);
        put(out, n_rot_k);
        put(out, n_rot_v);

        // quantized rows: [layer][k|v] -> (type, row size, rows)
        struct rows_t { int32_t type; uint64_t size_row; const uint8_t * data; };
        std::vector<rows_t> body(2*n_layer);
        for (uint32_t kv = 0; kv < 2; ++kv) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                rows_t & rt = body[kv*n_layer + il];
                rt.type     = r.get<int32_t>();
                rt.size_row = r.get<uint64_t>();
                rt.data     = r.bytes(cell_count*rt.size_row);
            }
        }

        // exact rows of the flagged cells
        std::vector<uint8_t> flags(cell_count, 0);
        std::vector<const uint8_t *> tail_rows(2*n_layer, nullptr);
        std::vector<uint64_t> tail_size_row(2*n_layer, 0);
        std::vector<int32_t> tail_index(cell_count, -1);
        if (word & STATE_HAS_TAIL) {
            const uint8_t * f = r.bytes(cell_count);
            if (!f) {
                { if (getenv("KV_TAIL_TEST_VERBOSE")) fprintf(stderr, "make_ref_state: parse error at line %d, offset %zu of %zu\n", __LINE__, r.off, in.size()); return {}; }
            }
            memcpy(flags.data(), f, cell_count);
            int32_t n_flagged = 0;
            for (uint32_t i = 0; i < cell_count; ++i) {
                if (flags[i] & 1) {
                    tail_index[i] = n_flagged++;
                }
            }
            const uint32_t n_layer_t = r.get<uint32_t>();
            if (n_layer_t != n_layer) {
                { if (getenv("KV_TAIL_TEST_VERBOSE")) fprintf(stderr, "make_ref_state: parse error at line %d, offset %zu of %zu\n", __LINE__, r.off, in.size()); return {}; }
            }
            for (uint32_t il = 0; il < n_layer; ++il) {
                for (uint32_t kv = 0; kv < 2; ++kv) {
                    const int32_t type = r.get<int32_t>();
                    tail_size_row[kv*n_layer + il] = r.get<uint64_t>();
                    if (type != GGML_TYPE_F16) {
                        { if (getenv("KV_TAIL_TEST_VERBOSE")) fprintf(stderr, "make_ref_state: parse error at line %d, offset %zu of %zu\n", __LINE__, r.off, in.size()); return {}; }
                    }
                    tail_rows[kv*n_layer + il] = r.bytes(n_flagged*tail_size_row[kv*n_layer + il]);
                }
            }
        }
        if (!r.ok) {
            { if (getenv("KV_TAIL_TEST_VERBOSE")) fprintf(stderr, "make_ref_state: parse error at line %d, offset %zu of %zu\n", __LINE__, r.off, in.size()); return {}; }
        }

        for (uint32_t kv = 0; kv < 2; ++kv) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                const rows_t & rt = body[kv*n_layer + il];
                const ggml_type type = (ggml_type) rt.type;
                const int64_t n_el = (int64_t) (rt.size_row/ggml_type_size(type))*ggml_blck_size(type);
                put<int32_t>(out, GGML_TYPE_F16);
                put<uint64_t>(out, (uint64_t) n_el*sizeof(ggml_fp16_t));
                std::vector<float> f32(n_el);
                std::vector<ggml_fp16_t> f16(n_el);
                for (uint32_t i = 0; i < cell_count; ++i) {
                    if (rule.exact(pos[i])) {
                        if (tail_index[i] < 0) {
                            // the context should hold an exact copy of this row but does not
                            (*n_missing)++;
                        } else {
                            const uint64_t sr = tail_size_row[kv*n_layer + il];
                            if (sr != (uint64_t) n_el*sizeof(ggml_fp16_t)) {
                                { if (getenv("KV_TAIL_TEST_VERBOSE")) fprintf(stderr, "make_ref_state: parse error at line %d, offset %zu of %zu\n", __LINE__, r.off, in.size()); return {}; }
                            }
                            const uint8_t * src = tail_rows[kv*n_layer + il] + tail_index[i]*sr;
                            out.insert(out.end(), src, src + sr);
                            continue;
                        }
                    }
                    const uint8_t * src = rt.data + i*rt.size_row;
                    if (type == GGML_TYPE_F16) {
                        out.insert(out.end(), src, src + rt.size_row);
                        continue;
                    }
                    ggml_get_type_traits(type)->to_float(src, f32.data(), n_el);
                    ggml_fp32_to_fp16_row(f32.data(), f16.data(), n_el);
                    const uint8_t * p = (const uint8_t *) f16.data();
                    out.insert(out.end(), p, p + n_el*sizeof(ggml_fp16_t));
                }
            }
        }
    }
    if (!r.ok) {
        { if (getenv("KV_TAIL_TEST_VERBOSE")) fprintf(stderr, "make_ref_state: parse error at line %d, offset %zu of %zu\n", __LINE__, r.off, in.size()); return {}; }
    }
    // the rest of the memory (recurrent state, indexer keys) as it is
    out.insert(out.end(), in.begin() + r.off, in.end());
    return out;
}

struct model_case {
    const char * file;
    const char * name;
    bool         can_shift;
    bool         qsa;
    ggml_type    k_exact_test;  // K type of the exact-all test (a)
    ggml_type    v_exact_test;
    ggml_type    k_ref_test;    // K type of the reference test (c)
    ggml_type    v_ref_test;
};

static std::vector<llama_token> make_tokens(int n, int n_vocab, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<llama_token> t(n);
    for (auto & x : t) {
        x = (llama_token) (rng() % (uint32_t) n_vocab);
    }
    return t;
}

// (c): decode `toks` from position p0 one token at a time in ctx_tail and, from the state before each token, in an
// F16 reference context; compare the logits. Returns the largest relative difference (and the smallest difference of
// a reference with a window one position longer, which must be much larger).
// n_missing_out: rows inside the window without an exact copy are expected (counted there) instead of failing the check
static void check_against_reference(llama_context * ctx_tail, llama_context * ctx_ref, const std::vector<llama_token> & toks,
        size_t i0, size_t i1, llama_pos p0, const tail_rule & base, const char * what, double tol, double separation,
        int * n_missing_out = nullptr) {
    double worst = 0.0;
    // the largest change a window one position longer makes: an off-by-one in the window shows at least there
    double contrast = 0.0;
    int n_missing = 0;
    for (size_t i = i0; i < i1; ++i) {
        const llama_pos p = p0 + (llama_pos) (i - i0);
        const std::vector<uint8_t> st = get_seq_state(ctx_tail, 0);

        std::vector<std::vector<float>> l_tail, l_ref, l_alt;
        if (!decode(ctx_tail, toks, i, i + 1, p, 0, 1, &l_tail)) {
            CHECK(false, "%s: decode failed in the tail context at %d", what, p);
            return;
        }

        tail_rule rule = base;
        rule.p_q = p;
        const std::vector<uint8_t> ref = make_ref_state(st, rule, &n_missing);
        CHECK(!ref.empty(), "%s: could not parse the state at %d", what, p);
        if (ref.empty()) {
            return;
        }
        CHECK(llama_state_seq_set_data(ctx_ref, ref.data(), ref.size(), 0) == ref.size(), "%s: reference state load failed at %d", what, p);
        if (!decode(ctx_ref, toks, i, i + 1, p, 0, 1, &l_ref)) {
            CHECK(false, "%s: decode failed in the reference context at %d", what, p);
            return;
        }
        worst = std::max(worst, max_rel_diff(l_tail, l_ref));

        // a window one position longer: one more row read exact
        tail_rule alt = rule;
        alt.n_tail += 1;
        int dummy = 0;
        const std::vector<uint8_t> ref_alt = make_ref_state(st, alt, &dummy);
        if (!ref_alt.empty() && p - base.n_tail >= base.n_head) {
            llama_state_seq_set_data(ctx_ref, ref_alt.data(), ref_alt.size(), 0);
            if (decode(ctx_ref, toks, i, i + 1, p, 0, 1, &l_alt)) {
                contrast = std::max(contrast, max_rel_diff(l_alt, l_ref));
            }
        }
    }
    printf("  %-44s max rel diff %.2e (window one longer: up to %.2e), rows without copy %d\n", what, worst, contrast, n_missing);
    if (n_missing_out) {
        *n_missing_out = n_missing;
    } else {
        CHECK(n_missing == 0, "%s: %d rows inside the window had no exact copy", what, n_missing);
    }
    CHECK(worst <= tol, "%s: logits differ from the reference by %.3e > %.1e", what, worst, tol);
    // the agreement must be much closer than what an off-by-one window would give, or the check proves nothing
    CHECK(separation == 0.0 || contrast >= separation*worst,
            "%s: a window one longer (%.3e) is not %.0fx further from the reference than the tail (%.3e)", what, contrast, separation, worst);
}

// --gpu: the tail context with every layer on the GPU against the same on the CPU; a prompt in ubatches of 16 (the
// prompt-processing kernels) and single tokens (the vector kernel)
static void run_model_gpu(const std::string & dir, const model_case & mc) {
    printf("%s, GPU against CPU\n", mc.name);

    llama_model_params mp_cpu = llama_model_default_params();
    static ggml_backend_dev_t devs_cpu[2] = { nullptr, nullptr };
    devs_cpu[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    mp_cpu.devices = devs_cpu;
    mp_cpu.progress_callback = silent_progress;

    llama_model_params mp_gpu = llama_model_default_params();
    static ggml_backend_dev_t devs_gpu[2] = { nullptr, nullptr };
    devs_gpu[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!devs_gpu[0]) {
        CHECK(false, "--gpu: no GPU device");
        return;
    }
    mp_gpu.devices = devs_gpu;
    mp_gpu.n_gpu_layers = 999;
    mp_gpu.progress_callback = silent_progress;

    llama_model * m_cpu = llama_model_load_from_file((dir + "/" + mc.file).c_str(), mp_cpu);
    llama_model * m_gpu = llama_model_load_from_file((dir + "/" + mc.file).c_str(), mp_gpu);
    if (!m_cpu || !m_gpu) {
        CHECK(false, "cannot load %s", mc.file);
        llama_model_free(m_cpu);
        llama_model_free(m_gpu);
        return;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m_cpu));
    const std::vector<llama_token> toks = make_tokens(120, n_vocab, 7);

    const std::pair<ggml_type, ggml_type> types[] = {
        { GGML_TYPE_Q8_0,     GGML_TYPE_Q8_0     },
        { GGML_TYPE_Q4_0,     GGML_TYPE_Q4_0     },
        { GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0 },
        { GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO3_0 },
        { GGML_TYPE_Q8_0,     GGML_TYPE_TURBO2_0 },
    };
    for (const auto & [tk, tv] : types) {
        ctx_opts o;
        o.type_k  = mc.qsa ? GGML_TYPE_F16 : tk;
        o.type_v  = tv;
        o.kv_tail = 16;
        o.kv_head = 4;
        ctx_opts o_plain = o;
        o_plain.kv_tail = 0;

        llama_context * c_cpu       = make_ctx(m_cpu, o);
        llama_context * c_gpu       = make_ctx(m_gpu, o);
        llama_context * c_plain     = make_ctx(m_gpu, o_plain);
        llama_context * c_cpu_plain = make_ctx(m_cpu, o_plain);
        CHECK(c_cpu && c_gpu && c_plain && c_cpu_plain, "--gpu: context creation failed for %s/%s", ggml_type_name(o.type_k), ggml_type_name(o.type_v));
        if (c_cpu && c_gpu && c_plain && c_cpu_plain) {
            std::vector<std::vector<float>> a, b, c, d;
            bool ok = decode(c_cpu,       toks, 0, 64, 0, 0, 16, &a) && decode(c_cpu,       toks, 64, 80, 64, 0, 1, &a);
            ok = ok && decode(c_gpu,       toks, 0, 64, 0, 0, 16, &b) && decode(c_gpu,       toks, 64, 80, 64, 0, 1, &b);
            ok = ok && decode(c_plain,     toks, 0, 64, 0, 0, 16, &c) && decode(c_plain,     toks, 64, 80, 64, 0, 1, &c);
            ok = ok && decode(c_cpu_plain, toks, 0, 64, 0, 0, 16, &d) && decode(c_cpu_plain, toks, 64, 80, 64, 0, 1, &d);
            CHECK(ok, "--gpu: decode failed");
            const double d_xb    = max_rel_diff(b, a); // GPU against CPU, both with the tail
            const double d_xb_pl = max_rel_diff(c, d); // GPU against CPU, both without it: the backends' own difference
            const double d_tail  = max_rel_diff(b, c); // what the tail changes on the GPU
            printf("  %s/%s tail 16: GPU vs CPU %.2e (without the tail %.2e), GPU with vs without the tail %.2e\n",
                    ggml_type_name(o.type_k), ggml_type_name(o.type_v), d_xb, d_xb_pl, d_tail);
            // the tail path must agree across the backends as well as the plain cache does, and the tail must
            // visibly act on the GPU (ignored there, the GPU would be about d_tail away from the CPU)
            CHECK(d_xb <= 2*d_xb_pl + 1e-5, "--gpu: %s/%s with the tail GPU and CPU differ by %.3e, without it by %.3e",
                    ggml_type_name(o.type_k), ggml_type_name(o.type_v), d_xb, d_xb_pl);
            CHECK(d_xb*2 <= d_tail, "--gpu: %s/%s GPU against CPU (%.3e) is not below the effect of the tail (%.3e)",
                    ggml_type_name(o.type_k), ggml_type_name(o.type_v), d_xb, d_tail);
        }
        llama_free(c_cpu);
        llama_free(c_gpu);
        llama_free(c_plain);
        llama_free(c_cpu_plain);
    }

    llama_model_free(m_cpu);
    llama_model_free(m_gpu);
}

static void run_model(const std::string & dir, const model_case & mc) {
    printf("%s\n", mc.name);

    llama_model_params mp = llama_model_default_params();
    static ggml_backend_dev_t devs[2] = { nullptr, nullptr };
    devs[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    mp.devices = devs;
    mp.progress_callback = silent_progress;
    llama_model * model = llama_model_load_from_file((dir + "/" + mc.file).c_str(), mp);
    if (!model) {
        CHECK(false, "cannot load %s", mc.file);
        return;
    }
    // the attention rotation applies to quantized caches only; off, a quantized and an F16 cache store the same
    // vectors, so (a) can compare them bit for bit
    llama_model_set_attn_rot(model, false);

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const std::vector<llama_token> toks = make_tokens(120, n_vocab, 42);

    // (a) a tail covering the whole context: bit-identical to an F16 cache. 96 tokens in ubatches of 16 (the CPU
    // reference path for both: fewer than 64 queries and 256 cells), then 8 single tokens
    {
        ctx_opts o_f16;
        ctx_opts o_tail;
        o_tail.type_k  = mc.k_exact_test;
        o_tail.type_v  = mc.v_exact_test;
        o_tail.kv_tail = 256;
        o_tail.kv_head = 0;
        llama_context * c_f16  = make_ctx(model, o_f16);
        llama_context * c_tail = make_ctx(model, o_tail);
        CHECK(c_f16 && c_tail, "(a) context creation failed");
        if (c_f16 && c_tail) {
            std::vector<std::vector<float>> a, b;
            bool ok = decode(c_f16, toks, 0, 96, 0, 0, 16, &a) && decode(c_f16, toks, 96, 104, 96, 0, 1, &a);
            ok = ok && decode(c_tail, toks, 0, 96, 0, 0, 16, &b) && decode(c_tail, toks, 96, 104, 96, 0, 1, &b);
            CHECK(ok, "(a) decode failed");
            const bool eq = ok && bit_equal(a, b);
            printf("  (a) tail >= context, %s/%s vs F16 cache: %s (max rel diff %.2e)\n",
                    ggml_type_name(o_tail.type_k), ggml_type_name(o_tail.type_v), eq ? "bit-identical" : "DIFFERENT", max_rel_diff(a, b));
            CHECK(eq, "(a) logits differ from the F16 cache");
        }
        llama_free(c_f16);
        llama_free(c_tail);
    }

    // turbo rows are stored rotated (like the quantized turbo rows), so an all-exact turbo cache is an F16 cache in
    // another basis: equal up to rounding, and much closer than the turbo cache itself
    {
        for (ggml_type t : { GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO4_0 }) {
            ctx_opts o_f16;
            ctx_opts o_turbo;
            o_turbo.type_k = mc.qsa ? GGML_TYPE_F16 : t;
            o_turbo.type_v = t;
            ctx_opts o_tail = o_turbo;
            o_tail.kv_tail = 256;
            llama_context * c_f16   = make_ctx(model, o_f16);
            llama_context * c_turbo = make_ctx(model, o_turbo);
            llama_context * c_tail  = make_ctx(model, o_tail);
            CHECK(c_f16 && c_turbo && c_tail, "(a) turbo context creation failed");
            if (c_f16 && c_turbo && c_tail) {
                std::vector<std::vector<float>> a, b, c;
                bool ok = decode(c_f16,   toks, 0, 48, 0, 0, 16, &a) && decode(c_f16,   toks, 48, 52, 48, 0, 1, &a);
                ok = ok && decode(c_turbo, toks, 0, 48, 0, 0, 16, &b) && decode(c_turbo, toks, 48, 52, 48, 0, 1, &b);
                ok = ok && decode(c_tail,  toks, 0, 48, 0, 0, 16, &c) && decode(c_tail,  toks, 48, 52, 48, 0, 1, &c);
                CHECK(ok, "(a) turbo decode failed");
                const double d_tail  = max_rel_diff(c, a);
                const double d_turbo = max_rel_diff(b, a);
                printf("  (a) tail >= context, %s/%s vs F16 cache: max rel diff %.2e (the plain %s cache: %.2e)\n",
                        ggml_type_name(o_tail.type_k), ggml_type_name(o_tail.type_v), d_tail, ggml_type_name(t), d_turbo);
                CHECK((g_k_sensitive || d_tail <= 1e-4) && d_tail*100 <= d_turbo,
                        "(a) an all-exact %s cache is not close to the F16 cache", ggml_type_name(t));
            }
            llama_free(c_f16);
            llama_free(c_turbo);
            llama_free(c_tail);
        }
    }

    if (g_k_sensitive) {
        // the first (c) check only, by the separation from a window one longer
        const int32_t N = 8;
        const int32_t M = 3;
        ctx_opts o;
        o.type_k  = mc.k_ref_test;
        o.type_v  = mc.v_ref_test;
        o.kv_tail = N;
        o.kv_head = M;
        llama_context * c   = make_ctx(model, o);
        llama_context * ref = make_ctx(model, ctx_opts{});
        CHECK(c && ref, "(c) context creation failed");
        if (c && ref) {
            CHECK(decode(c, toks, 0, 20, 0, 0, 16, nullptr), "(c) prompt decode failed");
            check_against_reference(c, ref, toks, 20, 44, 20, { 0, N, M }, "(c) tail 8, head 3", INFINITY, 5.0);
        }
        llama_free(c);
        llama_free(ref);
        llama_model_free(model);
        return;
    }

    // (b) --kv-tail 0 is the plain quantized cache
    for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        ctx_opts o;
        o.type_k = mc.qsa ? GGML_TYPE_F16 : t;
        o.type_v = t;
        ctx_opts o0 = o;
        o0.kv_tail = 0;
        o0.kv_head = 128;
        llama_context * c1 = make_ctx(model, o);
        llama_context * c2 = make_ctx(model, o0);
        CHECK(c1 && c2, "(b) context creation failed");
        if (c1 && c2) {
            std::vector<std::vector<float>> a, b;
            bool ok = decode(c1, toks, 0, 64, 0, 0, 16, &a) && decode(c1, toks, 64, 70, 64, 0, 1, &a);
            ok = ok && decode(c2, toks, 0, 64, 0, 0, 16, &b) && decode(c2, toks, 64, 70, 64, 0, 1, &b);
            CHECK(ok && bit_equal(a, b), "(b) --kv-tail 0 differs from the plain %s cache", ggml_type_name(t));
            CHECK(llama_kv_tail_bytes(c2) == 0, "(b) --kv-tail 0 allocated a tail");
            printf("  (b) --kv-tail 0, %s: %s\n", ggml_type_name(t), ok && bit_equal(a, b) ? "bit-identical" : "DIFFERENT");
        }
        llama_free(c1);
        llama_free(c2);
    }

    // (c) and (e): a short tail against the reference built from the context's own state
    {
        const int32_t N = 8;
        const int32_t M = 3;
        ctx_opts o;
        o.type_k  = mc.k_ref_test;
        o.type_v  = mc.v_ref_test;
        o.kv_tail = N;
        o.kv_head = M;
        o.n_seq   = 2;
        ctx_opts o_ref;
        o_ref.n_seq = 2;
        llama_context * c   = make_ctx(model, o);
        llama_context * ref = make_ctx(model, o_ref);
        CHECK(c && ref, "(c) context creation failed");
        if (c && ref) {
            // the fixture draws new weights on every run: measured 2e-7 to 2e-5 against the reference, while a window
            // one position longer moves the logits 8 to 130 times further. So: a ceiling well above the noise, and
            // the separation from an off-by-one window as the real criterion
            const double tol      = 1e-4;
            const double contrast = 5.0;
            const tail_rule rule = { 0, N, M };
            // prompt as one batch (rows exact per query inside the batch), then token by token
            CHECK(decode(c, toks, 0, 20, 0, 0, 16, nullptr), "(c) prompt decode failed");
            check_against_reference(c, ref, toks, 20, 44, 20, rule, "(c) tail 8, head 3", tol, contrast);

            llama_memory_t mem = llama_get_memory(c);

            // (e) rollback inside the tail: remove the newest 5 positions, decode other tokens there (the recurrent
            // state of the hybrid models cannot roll back without snapshots, so only the plain cache)
            if (mc.can_shift) {
                CHECK(llama_memory_seq_rm(mem, 0, 39, -1), "(e) rollback refused");
                check_against_reference(c, ref, toks, 60, 72, 39, rule, "(e) after a rollback of 5", tol, contrast);
            } else {
                CHECK(decode(c, toks, 60, 67, 44, 0, 16, nullptr), "(e) decode failed");
            }

            // (e) a second sequence sharing the prefix, extended and removed again
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            CHECK(decode(c, toks, 80, 86, 51, 1, 16, nullptr), "(e) decode of sequence 1 failed");
            llama_memory_seq_rm(mem, 1, -1, -1);
            check_against_reference(c, ref, toks, 86, 92, 51, rule, "(e) after removing sequence 1", tol, contrast);

            // (e) context shift: drop positions [n_keep, n_keep + 16) and move the rest down
            if (mc.can_shift) {
                const llama_pos n_keep = M;
                const llama_pos n_disc = 16;
                const llama_pos p_end  = llama_memory_seq_pos_max(mem, 0) + 1;
                llama_memory_seq_rm (mem, 0, n_keep, n_keep + n_disc);
                llama_memory_seq_add(mem, 0, n_keep + n_disc, p_end, -n_disc);
                // the next decode applies the pending K shift; a state written before it would hold unshifted rows
                CHECK(decode(c, toks, 92, 93, p_end - n_disc, 0, 1, nullptr), "(e) decode after the shift failed");
                check_against_reference(c, ref, toks, 93, 104, p_end - n_disc + 1, rule, "(e) after a context shift", tol, contrast);
            }
        }
        llama_free(c);
        llama_free(ref);
    }

    // (c) with q8_0: its quantization error is so small on these models that a window one longer barely shows, so
    // only the agreement with the reference is required
    for (ggml_type t : { GGML_TYPE_Q8_0 }) {
        ctx_opts o;
        o.type_k  = mc.qsa ? GGML_TYPE_F16 : t;
        o.type_v  = t;
        o.kv_tail = 8;
        o.kv_head = 3;
        llama_context * c   = make_ctx(model, o);
        llama_context * ref = make_ctx(model, ctx_opts{});
        CHECK(c && ref, "(c) context creation failed");
        if (c && ref) {
            CHECK(decode(c, toks, 0, 20, 0, 0, 16, nullptr), "(c) prompt decode failed");
            char what[64];
            snprintf(what, sizeof(what), "(c) %s/%s tail 8, head 3", ggml_type_name(o.type_k), ggml_type_name(o.type_v));
            check_against_reference(c, ref, toks, 20, 30, 20, { 0, 8, 3 }, what, 1e-4, 0.0);
        }
        llama_free(c);
        llama_free(ref);
    }

    // (d) state round trip with the tail, and states written with and without one
    {
        ctx_opts o;
        o.type_k  = mc.qsa ? GGML_TYPE_F16 : GGML_TYPE_Q4_0;
        o.type_v  = GGML_TYPE_Q4_0;
        o.kv_tail = 16;
        o.kv_head = 4;
        ctx_opts o_plain = o;
        o_plain.kv_tail = 0;

        llama_context * c1 = make_ctx(model, o);
        llama_context * c2 = make_ctx(model, o);
        llama_context * cp = make_ctx(model, o_plain);
        CHECK(c1 && c2 && cp, "(d) context creation failed");
        if (c1 && c2 && cp) {
            CHECK(decode(c1, toks, 0, 40, 0, 0, 16, nullptr), "(d) decode failed");
            const std::vector<uint8_t> st = get_seq_state(c1, 0);
            CHECK(llama_state_seq_set_data(c2, st.data(), st.size(), 0) == st.size(), "(d) restore into a tail context failed");
            CHECK(llama_kv_tail_used(c1, 0) == llama_kv_tail_used(c2, 0), "(d) restored %u exact rows, saved %u",
                    llama_kv_tail_used(c2, 0), llama_kv_tail_used(c1, 0));
            std::vector<std::vector<float>> a, b;
            bool ok = decode(c1, toks, 40, 48, 40, 0, 1, &a) && decode(c2, toks, 40, 48, 40, 0, 1, &b);
            CHECK(ok && bit_equal(a, b), "(d) a restored tail context continues differently");
            printf("  (d) save/restore with the tail: %s, %u exact rows\n", ok && bit_equal(a, b) ? "bit-identical" : "DIFFERENT",
                    llama_kv_tail_used(c2, 0));

            // a tail state into a context without a tail: the tail section is read and dropped
            CHECK(llama_state_seq_set_data(cp, st.data(), st.size(), 0) == st.size(), "(d) a tail state does not load without a tail");

            // a state without a tail into a tail context
            llama_memory_seq_rm(llama_get_memory(cp), 0, -1, -1);
            CHECK(decode(cp, toks, 0, 40, 0, 0, 16, nullptr), "(d) decode failed");
            const std::vector<uint8_t> st_plain = get_seq_state(cp, 0);
            CHECK(st.size() > st_plain.size(), "(d) the tail state is not larger than the plain one");
            llama_memory_seq_rm(llama_get_memory(c2), 0, -1, -1);
            const size_t n_read = llama_state_seq_set_data(c2, st_plain.data(), st_plain.size(), 0);
            CHECK(n_read == st_plain.size(), "(d) a state without a tail does not load into a tail context");
            CHECK(llama_kv_tail_used(c2, 0) == 0, "(d) rows restored without exact data got exact copies");
            std::vector<std::vector<float>> d;
            CHECK(decode(c2, toks, 40, 44, 40, 0, 1, &d), "(d) decode after loading an old state failed");
            printf("  (d) old state into a tail context: loads (%zu bytes), tail state into a plain context: loads\n", n_read);
        }
        llama_free(c1);
        llama_free(c2);
        llama_free(cp);
    }

    // (f) the tail size: S = pad256(n_seq*(M + N + R) + n_ubatch) with R = max(64, N/8) or as given, capped at the cache
    // size, and S F16 rows per layer and stream, i.e. S/kv_size of an F16 cache of the same layers
    {
        struct sz { int32_t N, M; uint32_t n_seq, n_ubatch, n_ctx; int32_t R; };
        for (const sz & z : { sz{ 8, 3, 1, 16, 1024, -1 }, sz{ 300, 128, 1, 64, 2048, -1 }, sz{ 100, 16, 2, 32, 1024, -1 },
                              sz{ 2000, 128, 1, 512, 1024, -1 }, sz{ 1500, 128, 1, 64, 4096, -1 }, sz{ 300, 16, 1, 16, 2048, 10 } }) {
            ctx_opts o;
            o.type_k   = mc.qsa ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
            o.type_v   = GGML_TYPE_Q8_0;
            o.kv_tail  = z.N;
            o.kv_head  = z.M;
            o.n_seq    = z.n_seq;
            o.n_ubatch = z.n_ubatch;
            o.n_ctx    = z.n_ctx;
            o.kv_tail_reserve = z.R;
            ctx_opts o16 = o;
            o16.type_k  = GGML_TYPE_F16;
            o16.type_v  = GGML_TYPE_F16;
            o16.kv_tail = 0;
            llama_context * c   = make_ctx(model, o);
            llama_context * c16 = make_ctx(model, o16);
            CHECK(c && c16, "(f) context creation failed");
            if (c && c16) {
                const uint32_t R        = z.R >= 0 ? (uint32_t) z.R : std::max<uint32_t>(64, (uint32_t) z.N/8);
                const uint64_t want_raw = (uint64_t) z.n_seq*(z.M + z.N + R) + z.n_ubatch;
                const uint32_t want_s   = (uint32_t) std::min<uint64_t>(GGML_PAD(want_raw, 256), GGML_PAD(z.n_ctx, 256));
                const uint32_t s        = llama_kv_tail_slots(c);
                const size_t   bytes    = llama_kv_tail_bytes(c);
                const size_t   f16      = llama_kv_attn_bytes(c16);
                const size_t   want_b   = f16/z.n_ctx*s;
                printf("  (f) N=%d M=%d R=%u seqs=%u ubatch=%u ctx=%u: %u slots (formula %u), %zu bytes (formula %zu)\n",
                        z.N, z.M, R, z.n_seq, z.n_ubatch, z.n_ctx, s, want_s, bytes, want_b);
                CHECK(s == want_s, "(f) %u slots, formula %u", s, want_s);
                CHECK(bytes == want_b, "(f) %zu bytes, formula %zu", bytes, want_b);
            }
            llama_free(c);
            llama_free(c16);
        }
    }

    // (g) the count of rows inside the window without an exact copy, N = 8, M = 3, reserve R = 4, prompt in ubatches of
    // 16 (the plain cache only: the recurrent state of the hybrid models cannot roll back without snapshots).
    // After 40 positions the copies cover 20..39 and the head 0..2 (the release before the last ubatch kept
    // positions > 31 - (N + R)).
    //  - rollback of 3 (within R): remove 37..39 and decode position 37; the release keeps 25..36, the window
    //    30..37 is exact: nothing counted.
    //  - rollback of 17 (deeper): remove 20..37 and decode 20..27 one at a time; 20..24 were released above and
    //    25..37 went with their cells, so the window of position p misses positions max(13, p - 7)..19: 7, 6, .., 1, 0
    //    rows, 28 in all, read quantized. The reference built from the state finds the same rows without a copy, and
    //    the logits still match it.
    if (mc.can_shift) {
        ctx_opts o;
        o.type_k          = GGML_TYPE_Q4_0;
        o.type_v          = GGML_TYPE_Q4_0;
        o.kv_tail         = 8;
        o.kv_head         = 3;
        o.kv_tail_reserve = 4;
        o.n_seq           = 1;
        ctx_opts o_ref;
        llama_context * c   = make_ctx(model, o);
        llama_context * ref = make_ctx(model, o_ref);
        CHECK(c && ref, "(g) context creation failed");
        if (c && ref) {
            llama_memory_t mem = llama_get_memory(c);
            CHECK(decode(c, toks, 0, 40, 0, 0, 16, nullptr), "(g) prompt decode failed");
            const uint64_t t0 = llama_kv_tail_missed_total(c);

            CHECK(llama_memory_seq_rm(mem, 0, 37, -1), "(g) rollback refused");
            CHECK(decode(c, toks, 50, 51, 37, 0, 1, nullptr), "(g) decode failed");
            const uint32_t m_within = llama_kv_tail_missed(c);
            const uint64_t t1 = llama_kv_tail_missed_total(c);

            CHECK(llama_memory_seq_rm(mem, 0, 20, -1), "(g) rollback refused");
            int n_ref_missing = 0;
            check_against_reference(c, ref, toks, 60, 68, 20, tail_rule{ 0, 8, 3 }, "(g) after a rollback of 17", 1e-4, 0.0, &n_ref_missing);
            const uint64_t t2 = llama_kv_tail_missed_total(c);
            const uint32_t m_last = llama_kv_tail_missed(c);
            // the reference counts a missing row once per layer and per K and V
            const int per_row  = 2*llama_model_n_layer(model);
            const int ref_rows = n_ref_missing/per_row;

            printf("  (g) rows without copy: rollback of 3: %u (total +%llu), rollback of 17: %llu over 8 tokens "
                    "(reference state: %d), last %u\n", m_within, (unsigned long long) (t1 - t0),
                    (unsigned long long) (t2 - t1), ref_rows, m_last);
            CHECK(m_within == 0 && t1 == t0, "(g) a rollback within the reserve left %u rows without copy", m_within);
            CHECK(t2 - t1 == 28, "(g) a rollback of 17 counted %llu rows without copy, expected 28", (unsigned long long) (t2 - t1));
            CHECK(n_ref_missing % per_row == 0 && ref_rows == 28, "(g) the reference state found %d rows without copy, expected 28", ref_rows);
            CHECK(m_last == 0, "(g) %u rows still without copy after the window passed", m_last);
        }
        llama_free(c);
        llama_free(ref);
    }

    // refused configurations
    {
        ctx_opts o;
        o.type_k = GGML_TYPE_Q8_0;
        o.type_v = GGML_TYPE_Q8_0;
        o.kv_tail = 16;
        o.fa = false;
        llama_context * c = make_ctx(model, o);
        CHECK(c == nullptr, "--kv-tail without flash attention was accepted");
        llama_free(c);

        ctx_opts o2;
        o2.kv_tail = 16;
        llama_context * c2 = make_ctx(model, o2);
        CHECK(c2 == nullptr, "--kv-tail with an F16 cache was accepted");
        llama_free(c2);
        printf("  refused: no flash attention, F16 K and V\n");

        // --split-mode tensor: the same file loaded over a meta device of the CPU (one device), refused before anything
        // is split
        llama_model_params mpt = llama_model_default_params();
        static ggml_backend_dev_t devs_t[2] = { nullptr, nullptr };
        devs_t[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        mpt.devices           = devs_t;
        mpt.split_mode        = LLAMA_SPLIT_MODE_TENSOR;
        mpt.progress_callback = silent_progress;
        llama_model * mt = llama_model_load_from_file((dir + "/" + mc.file).c_str(), mpt);
        CHECK(mt != nullptr, "cannot load %s with --split-mode tensor", mc.file);
        if (mt) {
            ctx_opts o3;
            o3.type_k  = GGML_TYPE_Q8_0;
            o3.type_v  = GGML_TYPE_Q8_0;
            o3.kv_tail = 16;
            llama_context * c3 = make_ctx(mt, o3);
            CHECK(c3 == nullptr, "--kv-tail with --split-mode tensor was accepted");
            llama_free(c3);
            // the same model without the tail still works, so the refusal is the tail's
            o3.kv_tail = 0;
            llama_context * c4 = make_ctx(mt, o3);
            CHECK(c4 != nullptr, "--split-mode tensor without --kv-tail failed as well");
            llama_free(c4);
            llama_model_free(mt);
            printf("  refused: --split-mode tensor\n");
        }
    }

    llama_model_free(model);
}

int main(int argc, char ** argv) {
    std::string dir;
    bool gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--models") == 0 && i + 1 < argc) {
            dir = argv[++i];
        } else if (strcmp(argv[i], "--gpu") == 0) {
            gpu = true;
        } else if (strcmp(argv[i], "--k-sensitive") == 0) {
            g_k_sensitive = true;
        }
    }
    if (dir.empty()) {
        fprintf(stderr, "usage: %s --models <dir with the generated test models>\n", argv[0]);
        return 1;
    }

    llama_log_set(log_quiet, nullptr);
    llama_backend_init();

    const model_case cases[] = {
        // plain KV cache
        { "llama-dense.gguf",   "llama (plain KV cache)",              true,  false,
          GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 },
        // hybrid: recurrent state + attention cache (M-RoPE: no in-place shift)
        { "qwen35-dense.gguf",  "qwen35 (hybrid)",                     false, false,
          GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 },
        // hybrid-idx: the indexer pool follows the K type, so K stays F16 where the test compares with an F16 cache
        { "qwen4exp-moe.gguf",  "qwen4exp (hybrid-idx, QSA)",          false, true,
          GGML_TYPE_F16,  GGML_TYPE_Q4_0, GGML_TYPE_F16,  GGML_TYPE_Q4_0 },
    };

    for (const auto & mc : cases) {
        if (gpu) {
            run_model_gpu(dir, mc);
        } else {
            run_model(dir, mc);
        }
    }

    llama_backend_free();

    printf("%s\n", g_fail == 0 ? "OK" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}

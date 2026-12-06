// Exact KV tail (--kv-tail / --kv-head, docs/development/kv-exact-tail.md) on synthetic models, on the CPU.
//
// Models from test-llama-archs with a fixed seed (the kv-tail-base-models fixture, tests/CMakeLists.txt): llama (plain KV
// cache), qwen35 (hybrid: recurrent + attention) and qwen4exp (hybrid-idx: recurrent + attention + indexer, QSA
// block-sparse attention). The separation checks below need a cache that matters to the logits; with fresh weights on
// every run (the shared generate-models fixture) about one draw in five leaves the QSA model's logits almost independent
// of its cache, and those checks fell into the F32 rounding of the logits. The weights are therefore fixed, and a run on
// weights where a turbo3 cache moves a model's logits by less than 1e-4 fails at once with that reason.
//
//   (a) a tail at least as long as the context: every logit bit-identical to an F16 cache
//   (b) --kv-tail 0: bit-identical to the plain quantized cache
//   (c) a short tail: the logits of each token equal those of a reference context with an F16 cache whose rows older
//       than the window (and not head rows) hold their quantized values and the others their exact values. The
//       reference state is built here from the tail context's own state (its quantized rows, its exact rows and, for
//       the hybrid models, its recurrent state and indexer keys), loaded into an F16 context and the token decoded
//       there. With q4_0 the CPU reads the quantized rows against Q in q8_0 and the reference reads their F16 values
//       against Q in F32; on these models that and the order of the sums stay between 8e-8 and 1e-5, while a window
//       one position longer moves the logits at least 8.8 times further where the cache matters to the logits (60
//       seeds of the fixture; an off-by-one window: about 1x): required, 5x.
//   (d) state save and restore with the tail round-trips bit for bit; a state written without a tail still loads
//       into a tail context, and a tail state into a context without one
//   (e) (c) still holds after a rollback inside the tail, a context shift and the removal of a second sequence
//   (f) the tail size matches the formula of the design note (default and explicit rollback reserve)
//   (g) rows inside the window without an exact copy are counted by the cache: none after a rollback within the
//       reserve, the expected rows after a deeper one (the same number the reference state finds), read quantized;
//       counted per sequence (a ubatch of another sequence in between does not drop the count), and repeated deep
//       rollbacks warn only when the running total has doubled since the last warning
//   (h) per-sequence streams (kv_unified off): (c) per stream, after a cross-stream seq_cp and after a per-stream
//       state round trip
//   (i) a prompt decoded in ubatches gives every query the logits token-by-token decoding gives it (the rule is per
//       query, not per batch), well below what the tail changes
//   (j) a long run (S < n_ctx, past several multiples of S) and two sequences far past their windows: (c) at the end,
//       no row inside a window without its copy
//   (k) rows sharing a position (M-RoPE model, one batch of 300 tokens at one position) exceed the slots: the oldest
//       give up their copies, are counted, and the logits still match the reference
// On the hybrid-idx model every check runs with a quantized K as well (the indexer pool takes the K type; its keys
// are converted to F16 for the reference, which is exact here because the fixture's indexer selects every cell).
// plus: the configurations the first version refuses (no flash attention, F16 K and V, one side exact, --split-mode tensor) fail at
// context creation, and with turbo caches (stored rotated, so not bit-identical) a tail covering the context stays
// close to an F16 cache.
//
// --gpu: instead of the above, the same contexts with every layer (or half of them) on the first GPU against the CPU
// (the backend that the checks above verify), with and without the tail: a short script (prompt batches, single
// tokens, batches of 2, 3 and 8, a rollback, a state round trip) and a long one (5135 positions, tail 1024, ubatches
// of 1024). With the tail GPU and CPU must agree about as well as they do without it; on the GPU alone, a tail covering
// the whole context must be much closer to an F16 cache than the plain quantized cache is (with --k-sensitive, on the
// models with weights 0.4, for every type pair; see the criteria below); the state round trip must hold on the GPU; no
// batch may grow the compute buffers reserved at start-up, and the tail passes must never fall back to the memory pool
// for their stream-k scratch. Plus the start-up refusals that need a device without the tail op (a head size the CUDA
// tail does not take).
//
// --k-sensitive: for models generated with larger weights (the fixture's 0.1 standard deviation gives nearly uniform
// attention, where K hardly changes the logits): (a), the turbo check (the exact K rows must be in the rotated basis
// of the quantized ones) and the first (c) check, with relative criteria only - the CPU reads quantized K against a
// q8_0 Q, which with larger weights moves the logits by about 1e-3 against the F16 reference. With --gpu: the check
// on the GPU alone is enforced (on the fixture's weights it is printed only).
//
// Fixture margins on the CPU (llama / qwen35 / qwen4exp), measured at the 2026-12 upstream convergence, whose merged
// test-llama-archs makes about ten times more KV-sensitive models from the same seed and stdev, so the fixtures in
// tests/CMakeLists.txt changed. A fixture change that moves these much should be a decision, not a side effect.
//   base set, now -d 0.03 -s 22: (a) the all-exact turbo3 tail differs from F16 by 5.8e-5 / 5.6e-5 / 8.7e-6, that is
//     3.4x / 3.6x / 23x below the 2e-4 ceiling, and the plain turbo3 cache is 810x / 702x / 494x further (rule
//     100x); the separations of (c), (e) and (h) are at least 78x / 68x / 65x, so 13x or more above their 5x rule.
//     The (a) ceiling was 1e-4 until the convergence follow-ups (1.7x / 1.8x / 11.5x below it, thin for other CPUs and
//     their dot product order); 2e-4 is still at least 12x below what a plain turbo cache moves the logits on these
//     models (turbo4 on qwen4exp: 2.5e-3), and the relative rule (100x) is unchanged.
//     Before (default stdev 0.1, -s 22, the old generator): 1.4e-5 / 2.0e-5 / 1.3e-6 (7.2x / 5.1x / 80x below the
//     1e-4 ceiling of then), 1043x / 563x / 523x, separations at least 83x / 85x / 47x. The old stdev with the new
//     generator misses the 1e-4 ceiling of (a) on every seed.
//   --k-sensitive set, now -d 0.12 -s 1: (a) plain/tail 529x / 576x / 527x (rule 100x), (c) separation 60x / 158x /
//     102x (rule 5x). Before (-d 0.4 -s 1, the old generator): 681x / 567x / 827x and 14x / 20x / 18x; -d 0.4 with the
//     new generator fails the (c) separation on four seeds of six.

#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
static bool g_k_sensitive = false;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "  FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static bool silent_progress(float, void *) { return true; }

// warnings counted while the test runs: the cache's "rows inside the window have no exact copy" (rate-limited, (g)) and
// the CUDA tail passes' "stream-k scratch ... taken from the pool" (never expected: the reservation covers it, --gpu)
static int g_warn_missed  = 0;
static int g_warn_scratch = 0;

static void log_quiet(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_WARN && text) {
        g_warn_missed  += strstr(text, "rows inside the window have no exact copy") != nullptr ? 1 : 0;
        g_warn_scratch += strstr(text, "stream-k scratch") != nullptr ? 1 : 0;
    }
    // KV_TAIL_TEST_VERBOSE=1: warnings and errors, =2: everything (also the debug lines)
    const char * v = getenv("KV_TAIL_TEST_VERBOSE");
    if (v && (level >= GGML_LOG_LEVEL_WARN || strcmp(v, "2") == 0)) {
        fputs(text, stderr);
    }
}

struct ctx_opts {
    ggml_type type_k   = GGML_TYPE_F16;
    ggml_type type_v   = GGML_TYPE_F16;
    int32_t   kv_tail  = 0;
    int32_t   kv_head  = 0;
    int32_t   kv_tail_reserve = -1;
    uint32_t  n_batch  = 256;
    bool      unified  = true;
    uint32_t  n_ctx    = 256;
    uint32_t  n_ubatch = 16;
    uint32_t  n_seq    = 1;
    bool      fa       = true;
};

static llama_context * make_ctx(llama_model * model, const ctx_opts & o) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = o.n_ctx;
    cp.n_batch         = o.n_batch;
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
    cp.kv_unified      = o.unified;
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

// the state of a KV cache without a tail (as the hybrid-idx indexer pool writes it) starting at `off`, with its rows
// converted to F16 into `out`; true only if it parses and ends exactly at the end of `in`. A sequence state has cells
// in one stream only (the sequence's); the other streams are a zero cell count each.
static bool convert_kv_section_f16(const std::vector<uint8_t> & in, size_t off, uint32_t n_stream_want, uint32_t cell_count_want,
        std::vector<uint8_t> & out) {
    reader r(in);
    r.off = off;
    out.clear();
    const uint32_t n_stream = r.get<uint32_t>();
    if (!r.ok || n_stream != n_stream_want || n_stream == 0 || n_stream > 64) {
        return false;
    }
    put(out, n_stream);
    bool seen = false;
    for (uint32_t s = 0; s < n_stream; ++s) {
        const uint32_t cell_count = r.get<uint32_t>();
        if (!r.ok) {
            return false;
        }
        put(out, cell_count);
        if (cell_count == 0) {
            continue;
        }
        if (seen || cell_count != cell_count_want) {
            return false;
        }
        seen = true;
        // the bytes the remaining (empty) streams take after this one
        const size_t rest = 4*(size_t) (n_stream - s - 1);
        bool parsed = false;
        for (size_t ext : { (size_t) 0, (size_t) 12 }) {
            reader q(in);
            q.off = r.off;
            std::vector<uint8_t> o;
            const size_t stride = 4 + 4 + ext + 4;
            const uint8_t * meta = q.bytes(cell_count*stride);
            if (!meta) {
                continue;
            }
            bool good = true;
            for (uint32_t i = 0; i < cell_count && good; ++i) {
                uint32_t n_seq_id;
                memcpy(&n_seq_id, meta + i*stride + 4, 4);
                good = n_seq_id == 1;
            }
            o.insert(o.end(), meta, meta + cell_count*stride);
            const uint32_t word    = q.get<uint32_t>();
            const uint32_t n_layer = q.get<uint32_t>();
            const uint32_t n_rot_k = q.get<uint32_t>();
            const uint32_t n_rot_v = q.get<uint32_t>();
            if (!good || !q.ok || word != 0 || n_layer == 0 || n_layer > 256) {
                continue;
            }
            put(o, word);
            put(o, n_layer);
            put(o, n_rot_k);
            put(o, n_rot_v);
            // K rows of every layer, then V rows of the layers that have them, up to where the empty streams start
            uint32_t n_rows_sets = 0;
            while (q.ok && q.off + rest < in.size() && n_rows_sets < 2*n_layer) {
                const int32_t  type     = q.get<int32_t>();
                const uint64_t size_row = q.get<uint64_t>();
                if (!q.ok || type < 0 || type >= GGML_TYPE_COUNT || size_row == 0 || size_row % ggml_type_size((ggml_type) type) != 0) {
                    good = false;
                    break;
                }
                const uint8_t * rows = q.bytes(cell_count*size_row);
                if (!rows) {
                    good = false;
                    break;
                }
                const int64_t n_el = (int64_t) (size_row/ggml_type_size((ggml_type) type))*ggml_blck_size((ggml_type) type);
                put<int32_t>(o, GGML_TYPE_F16);
                put<uint64_t>(o, (uint64_t) n_el*sizeof(ggml_fp16_t));
                std::vector<float> f32(n_el);
                std::vector<ggml_fp16_t> f16(n_el);
                for (uint32_t i = 0; i < cell_count; ++i) {
                    const uint8_t * src = rows + i*size_row;
                    if (type == GGML_TYPE_F16) {
                        o.insert(o.end(), src, src + size_row);
                        continue;
                    }
                    ggml_get_type_traits((ggml_type) type)->to_float(src, f32.data(), n_el);
                    ggml_fp32_to_fp16_row(f32.data(), f16.data(), n_el);
                    o.insert(o.end(), (const uint8_t *) f16.data(), (const uint8_t *) (f16.data() + n_el));
                }
                n_rows_sets++;
            }
            if (good && q.ok && q.off + rest == in.size() && n_rows_sets >= n_layer) {
                out.insert(out.end(), o.begin(), o.end());
                r.off = q.off;
                parsed = true;
                break;
            }
        }
        if (!parsed) {
            return false;
        }
    }
    return seen && r.ok && r.off == in.size();
}

// the first attention layer's K and V rows by position, from the attention section of a sequence state: the exact
// copies of a tail state (exact = true), or the rows of an F16 state. The first attention layer's K and V do not depend
// on the cache type (nothing before it attends), so a tail context's exact rows must equal an F16 context's rows of
// the same positions bit for bit; this checks the slot contents themselves, which the reference of (c) takes over.
// Returns false on a parse error.
static bool first_layer_rows(const std::vector<uint8_t> & in, bool exact,
        std::map<llama_pos, std::pair<std::vector<uint8_t>, std::vector<uint8_t>>> & rows) {
    reader r(in);
    rows.clear();
    r.get<uint32_t>(); // magic
    r.get<int32_t>();  // seq_id
    const uint32_t n_stream = r.get<uint32_t>();
    for (uint32_t s = 0; s < n_stream && r.ok; ++s) {
        const uint32_t cell_count = r.get<uint32_t>();
        if (cell_count == 0) {
            continue;
        }
        size_t ext = SIZE_MAX;
        for (size_t e : { (size_t) 0, (size_t) 12 }) {
            const size_t stride = 4 + 4 + e + 4;
            const size_t end    = r.off + cell_count*stride;
            if (end + 16 > in.size()) {
                continue;
            }
            uint32_t word;
            memcpy(&word, in.data() + end, 4);
            if (word == 0 || word == STATE_HAS_TAIL) {
                ext = e;
                break;
            }
        }
        if (ext == SIZE_MAX) {
            return false;
        }
        const size_t stride = 4 + 4 + ext + 4;
        std::vector<llama_pos> pos(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            memcpy(&pos[i], in.data() + r.off + i*stride, 4);
        }
        r.bytes(cell_count*stride);
        const uint32_t word    = r.get<uint32_t>();
        const uint32_t n_layer = r.get<uint32_t>();
        r.get<uint32_t>();
        r.get<uint32_t>();
        std::vector<std::pair<uint64_t, const uint8_t *>> body(2*n_layer);
        std::vector<int32_t> body_type(2*n_layer);
        for (uint32_t kv = 0; kv < 2; ++kv) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                body_type[kv*n_layer + il] = r.get<int32_t>();
                const uint64_t sr = r.get<uint64_t>();
                body[kv*n_layer + il] = { sr, r.bytes(cell_count*sr) };
            }
        }
        if (!r.ok) {
            return false;
        }
        if (!exact) {
            if (body_type[0] != GGML_TYPE_F16 || body_type[n_layer] != GGML_TYPE_F16) {
                return false;
            }
            for (uint32_t i = 0; i < cell_count; ++i) {
                const auto & k = body[0];
                const auto & v = body[n_layer];
                rows[pos[i]] = { std::vector<uint8_t>(k.second + i*k.first, k.second + (i + 1)*k.first),
                                 std::vector<uint8_t>(v.second + i*v.first, v.second + (i + 1)*v.first) };
            }
            continue;
        }
        if (!(word & STATE_HAS_TAIL)) {
            return false;
        }
        const uint8_t * flags = r.bytes(cell_count);
        const uint32_t n_layer_t = r.get<uint32_t>();
        if (!flags || n_layer_t != n_layer) {
            return false;
        }
        std::vector<int32_t> idx(cell_count, -1);
        int32_t n_flagged = 0;
        for (uint32_t i = 0; i < cell_count; ++i) {
            if (flags[i] & 1) {
                idx[i] = n_flagged++;
            }
        }
        for (uint32_t il = 0; il < n_layer; ++il) {
            const uint8_t * kv_rows[2] = { nullptr, nullptr };
            uint64_t        kv_sr[2]   = { 0, 0 };
            for (uint32_t kv = 0; kv < 2; ++kv) {
                r.get<int32_t>();
                kv_sr[kv]   = r.get<uint64_t>();
                kv_rows[kv] = r.bytes(n_flagged*kv_sr[kv]);
            }
            if (!r.ok) {
                return false;
            }
            if (il == 0) {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    if (idx[i] < 0) {
                        continue;
                    }
                    rows[pos[i]] = { std::vector<uint8_t>(kv_rows[0] + idx[i]*kv_sr[0], kv_rows[0] + (idx[i] + 1)*kv_sr[0]),
                                     std::vector<uint8_t>(kv_rows[1] + idx[i]*kv_sr[1], kv_rows[1] + (idx[i] + 1)*kv_sr[1]) };
                }
            }
        }
    }
    return r.ok;
}

// every exact row of the tail context's sequence `seq` equals the F16 context's row of the same position (sequence 0)
static void check_exact_rows(llama_context * ctx_tail, llama_seq_id seq, llama_context * ctx_f16, const char * what) {
    std::map<llama_pos, std::pair<std::vector<uint8_t>, std::vector<uint8_t>>> a, b;
    const bool ok_a = first_layer_rows(get_seq_state(ctx_tail, seq), true,  a);
    const bool ok_b = first_layer_rows(get_seq_state(ctx_f16,  0),   false, b);
    CHECK(ok_a && ok_b, "%s: could not parse the states", what);
    int n_eq = 0;
    int n_ne = 0;
    for (const auto & [p, kv] : a) {
        auto it = b.find(p);
        if (it == b.end()) {
            n_ne++;
            continue;
        }
        (kv == it->second ? n_eq : n_ne)++;
    }
    printf("  %-44s %d exact rows of the first attention layer, %d equal to the F16 cache's\n", what, (int) a.size(), n_eq);
    CHECK(ok_a && ok_b && n_ne == 0 && n_eq > 0, "%s: %d exact rows differ from the F16 cache's rows", what, n_ne);
}

// set per model in run_model: the state ends with the indexer pool's section (hybrid-idx), converted to F16 as well
static bool g_convert_indexer = false;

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
    uint32_t cell_count_attn = 0;
    const uint32_t n_stream_attn = n_stream;
    for (uint32_t s = 0; s < n_stream && r.ok; ++s) {
        const uint32_t cell_count = r.get<uint32_t>();
        put(out, cell_count);
        cell_count_attn = std::max(cell_count_attn, cell_count);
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
    // the rest of the memory (recurrent state, indexer keys) as it is; the indexer pool's keys follow the K type, so
    // they are converted to F16 for the reference context (its pool is F16). The indexer section is the last one; it
    // starts after the recurrent state, whose layout depends on the model, so it is found as the one offset from
    // which a KV section with the attention's cell count parses exactly to the end.
    if (!g_convert_indexer) {
        out.insert(out.end(), in.begin() + r.off, in.end());
        return out;
    }
    std::vector<uint8_t> idx;
    for (size_t off = r.off; off + 8 <= in.size(); ++off) {
        uint32_t a, b;
        memcpy(&a, in.data() + off, 4);
        memcpy(&b, in.data() + off + 4, 4);
        if (a == n_stream_attn && (b == 0 || b == cell_count_attn) && convert_kv_section_f16(in, off, n_stream_attn, cell_count_attn, idx)) {
            out.insert(out.end(), in.begin() + r.off, in.begin() + off);
            out.insert(out.end(), idx.begin(), idx.end());
            return out;
        }
    }
    { if (getenv("KV_TAIL_TEST_VERBOSE")) fprintf(stderr, "make_ref_state: no indexer section found\n"); return {}; }
}

struct model_case {
    const char * file;
    const char * name;
    bool         can_shift;
    bool         qsa;
    bool         mrope;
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
        int * n_missing_out = nullptr, llama_seq_id seq = 0) {
    double worst = 0.0;
    // the largest change a window one position longer makes: an off-by-one in the window shows at least there
    double contrast = 0.0;
    int n_missing = 0;
    for (size_t i = i0; i < i1; ++i) {
        const llama_pos p = p0 + (llama_pos) (i - i0);
        const std::vector<uint8_t> st = get_seq_state(ctx_tail, seq);

        std::vector<std::vector<float>> l_tail, l_ref, l_alt;
        if (!decode(ctx_tail, toks, i, i + 1, p, seq, 1, &l_tail)) {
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

// --gpu: the tail contexts with the layers on the GPU against the same on the CPU (the backend that the checks above
// verify), with and without the tail. GPU and CPU differ by a noise floor of their own (on a Blackwell consumer GPU,
// sm_120, about 8e-4 relative: the F16 arithmetic of its MMA kernels and matrix products; on a Pascal GPU 1e-7 to
// 4e-5 with the fixture's weights), the same with and without the tail. Per type pair:
//   - across the backends, with x = GPU against CPU with the tail and y = the same without it: x <= 2y + 1e-5, the
//     tail path agrees across the backends as well as the plain cache does. A GPU that ignored the tail would differ
//     from the CPU by the tail's effect as well, which on sm_120 is often below that floor (q8_0, whose rows are nearly
//     exact anyway, and the QSA model with the fixture's weights), so this alone cannot show that the GPU reads the
//     tail; it is printed together with w = GPU without the tail against CPU with it, for reference.
//   - on the GPU alone, where the matrix products and every other op are the same on both sides: with e = a tail
//     covering the whole context against an F16 cache and q = the plain quantized cache against the same F16 cache,
//     all three on the GPU over the same script, e*4 <= q: every row read exact must bring the result much closer to
//     the F16 cache than the quantized rows leave it. A GPU that ignored the tail (or read the quantized rows where
//     the tail holds exact ones) gives e = q. What remains of the device's noise in e is that of the attention kernels
//     themselves (two passes and a merge against one pass, F16 operands): on sm_120 e is 6e-5 to 4e-4 with the
//     fixture's weights, about what a q8_0 cache or the QSA model's long run changes (q/e 1.7 to 3.3), and 4e-4 to 2e-3
//     with weights 0.4, where q/e is 7 to 501 for every type pair (q8_0 7 to 10). So the check is enforced with
//     --k-sensitive (the 0.4-weight models: every type pair, the short script and the long run of 5135 positions,
//     every model) and only printed on the fixture's weights.

// the sum of the compute buffers of a context (llama_get_memory_breakdown)
static size_t compute_bytes(const llama_context * ctx) {
    size_t n = 0;
    for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
        n += mb.compute;
    }
    return n;
}

struct gpu_run {
    std::vector<std::vector<float>> logits;
    double rt          = 0.0;  // logits after a state round trip against the same tokens before it (same context)
    size_t compute_pre = 0;    // compute buffers after context creation
    size_t compute     = 0;    // ... after the run
};

// the script of the short run, the same on every backend:
//  1. a prompt of 64 tokens in ubatches of 16 (prompt kernels), 16 single tokens (decode kernels);
//  2. batches of 2, 3 and 8 tokens (speculative verification widths; none of them may grow the compute buffers);
//  3. the sequence state saved; 8 single tokens; on models that can roll back, the newest 6 removed and 6 other tokens
//     decoded there (inside the rollback reserve);
//  4. the context cleared, the state of 3 restored, the 8 tokens of 3 decoded again (round trip).
static bool gpu_script(llama_context * ctx, const std::vector<llama_token> & toks, const std::vector<llama_token> & alt,
        bool can_rollback, gpu_run & r) {
    r.compute_pre = compute_bytes(ctx);
    auto & out = r.logits;
    bool ok = decode(ctx, toks, 0, 64, 0, 0, 16, &out) && decode(ctx, toks, 64, 80, 64, 0, 1, &out);
    ok = ok && decode(ctx, toks, 80, 82, 80, 0, 2, &out) && decode(ctx, toks, 82, 85, 82, 0, 3, &out) &&
            decode(ctx, toks, 85, 93, 85, 0, 8, &out);
    if (!ok) {
        return false;
    }
    const std::vector<uint8_t> st = get_seq_state(ctx, 0);
    std::vector<std::vector<float>> l1, l3;
    ok = decode(ctx, toks, 93, 101, 93, 0, 1, &l1);
    if (ok && can_rollback) {
        ok = llama_memory_seq_rm(llama_get_memory(ctx), 0, 95, -1) && decode(ctx, alt, 0, 6, 95, 0, 1, &out);
    }
    if (ok) {
        llama_memory_clear(llama_get_memory(ctx), true);
        ok = llama_state_seq_set_data(ctx, st.data(), st.size(), 0) == st.size() && decode(ctx, toks, 93, 101, 93, 0, 1, &l3);
    }
    if (!ok) {
        return false;
    }
    r.rt = max_rel_diff(l3, l1);
    out.insert(out.end(), l1.begin(), l1.end());
    out.insert(out.end(), l3.begin(), l3.end());
    r.compute = compute_bytes(ctx);
    return true;
}

// the long run: a prompt of 5120 tokens in ubatches of 1024 (the mask scan, many KV blocks per stream-k tile) over a
// 1024-row tail and 128 head rows, then 4 single tokens and batches of 3 and 8
static bool gpu_script_long(llama_context * ctx, const std::vector<llama_token> & toks, gpu_run & r) {
    r.compute_pre = compute_bytes(ctx);
    auto & out = r.logits;
    const bool ok = decode(ctx, toks, 0, 5120, 0, 0, 1024, &out) && decode(ctx, toks, 5120, 5124, 5120, 0, 1, &out) &&
            decode(ctx, toks, 5124, 5127, 5124, 0, 3, &out) && decode(ctx, toks, 5127, 5135, 5127, 0, 8, &out);
    r.compute = compute_bytes(ctx);
    return ok;
}

// the first criterion above for one type pair; a = CPU with the tail, b = GPU with it, c = GPU without, d = CPU without
static void gpu_compare(const char * what, const gpu_run & a, const gpu_run & b, const gpu_run & c, const gpu_run & d) {
    const double x = max_rel_diff(b.logits, a.logits);
    const double y = max_rel_diff(c.logits, d.logits);
    const double w = max_rel_diff(c.logits, a.logits);
    const double z = max_rel_diff(b.logits, c.logits);
    printf("  %-40s GPU vs CPU %.2e (without the tail %.2e), GPU without vs CPU with the tail %.2e, tail effect on the "
            "GPU %.2e\n", what, x, y, w, z);
    CHECK(x <= 2*y + 1e-5, "--gpu: %s: with the tail GPU and CPU differ by %.3e, without it by %.3e", what, x, y);
    // a context's compute buffers must not grow after its reservation (every batch of 1 to 8 tokens and the
    // prompt batches fit what was reserved; docs/development/kv-exact-tail.md, memory)
    CHECK(b.compute == b.compute_pre, "--gpu: %s: the GPU compute buffers grew from %zu to %zu bytes after the "
            "reservation", what, b.compute_pre, b.compute);
}

// the second criterion, on the GPU alone: all = a tail covering the context, plain = the quantized cache without a tail,
// f16 = an F16 cache, all three on the GPU over the same script
static void gpu_compare_exact(const char * what, const gpu_run & all, const gpu_run & plain, const gpu_run & f16) {
    const double e = max_rel_diff(all.logits, f16.logits);
    const double q = max_rel_diff(plain.logits, f16.logits);
    printf("  %-40s on the GPU, against its F16 cache: tail over the whole context %.2e, plain cache %.2e (%.0fx)%s\n",
            what, e, q, e > 0 ? q/e : INFINITY, g_k_sensitive ? "" : ", not checked with these weights");
    CHECK(!g_k_sensitive || (q > 0 && e*4 <= q), "--gpu: %s: on the GPU a tail over the whole context is %.3e from the F16 cache, "
            "not much closer than the plain quantized cache (%.3e): the exact rows are not read", what, e, q);
}

static llama_model * load_model(const std::string & path, ggml_backend_dev_t dev, int32_t n_gpu_layers) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr }; // copied by the loader
    mp.devices           = devs;
    mp.n_gpu_layers      = n_gpu_layers;
    mp.progress_callback = silent_progress;
    return llama_model_load_from_file(path.c_str(), mp);
}

static void run_model_gpu(const std::string & dir, const model_case & mc) {
    printf("%s, GPU against CPU\n", mc.name);

    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev_gpu) {
        CHECK(false, "--gpu: no GPU device");
        return;
    }

    const std::string path = dir + "/" + mc.file;
    llama_model * m_cpu = load_model(path, dev_cpu, 0);
    llama_model * m_gpu = load_model(path, dev_gpu, 999);
    // a layer split: the first layers (and their cache) on the CPU, the last on the GPU
    const int32_t n_layer = m_cpu ? llama_model_n_layer(m_cpu) : 0;
    llama_model * m_split = load_model(path, dev_gpu, std::max(1, n_layer/2));
    if (!m_cpu || !m_gpu || !m_split) {
        CHECK(false, "cannot load %s", mc.file);
        llama_model_free(m_cpu);
        llama_model_free(m_gpu);
        llama_model_free(m_split);
        return;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m_cpu));
    const std::vector<llama_token> toks      = make_tokens(128, n_vocab, 7);
    const std::vector<llama_token> alt       = make_tokens(8, n_vocab, 8);
    const std::vector<llama_token> toks_long = make_tokens(5136, n_vocab, 9);

    const std::pair<ggml_type, ggml_type> types[] = {
        { GGML_TYPE_Q8_0,     GGML_TYPE_Q8_0     },
        { GGML_TYPE_Q4_0,     GGML_TYPE_Q4_0     },
        { GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0 },
        { GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO3_0 },
        { GGML_TYPE_Q8_0,     GGML_TYPE_TURBO2_0 },
    };

    // the F16 caches on the GPU, for the second criterion: the short script and the long run
    gpu_run f16_short;
    gpu_run f16_long;
    bool f16_ok = true;
    {
        ctx_opts o;
        llama_context * c = make_ctx(m_gpu, o);
        f16_ok = c != nullptr && gpu_script(c, toks, alt, mc.can_shift, f16_short);
        llama_free(c);
        o.n_ctx    = 6144;
        o.n_batch  = 1024;
        o.n_ubatch = 1024;
        c = f16_ok ? make_ctx(m_gpu, o) : nullptr;
        f16_ok = c != nullptr && gpu_script_long(c, toks_long, f16_long);
        llama_free(c);
        CHECK(f16_ok, "--gpu: the F16 cache on the GPU: context creation or decode failed");
    }

    for (const auto & [tk, tv] : types) {
        const bool more = tk == GGML_TYPE_Q4_0 || tk == GGML_TYPE_TURBO4_0; // the long run and the layer split

        ctx_opts o;
        o.type_k  = tk;
        o.type_v  = tv;
        o.kv_tail = 16;
        o.kv_head = 4;
        ctx_opts o_plain = o;
        o_plain.kv_tail = 0;

        char what[96];
        snprintf(what, sizeof(what), "%s/%s tail 16", ggml_type_name(tk), ggml_type_name(tv));

        // the short script on CPU and GPU, with and without the tail
        {
            gpu_run r[4];
            llama_model * mods[4] = { m_cpu, m_gpu, m_gpu, m_cpu };
            const ctx_opts * opts[4] = { &o, &o, &o_plain, &o_plain };
            bool ok = true;
            for (int i = 0; i < 4 && ok; ++i) {
                llama_context * c = make_ctx(mods[i], *opts[i]);
                ok = c != nullptr && gpu_script(c, toks, alt, mc.can_shift, r[i]);
                llama_free(c);
            }
            CHECK(ok, "--gpu: %s: context creation or decode failed", what);
            if (ok) {
                gpu_compare(what, r[0], r[1], r[2], r[3]);
                printf("  %-40s state round trip: GPU %.2e, CPU %.2e\n", "", r[1].rt, r[0].rt);
                CHECK(r[1].rt <= 1e-4, "--gpu: %s: the GPU state round trip changed the logits by %.3e", what, r[1].rt);
            }

            // the tail over the whole context on the GPU against its F16 cache and its plain quantized cache (r[2])
            ctx_opts o_all = o;
            o_all.kv_tail = (int32_t) o.n_ctx;
            o_all.kv_head = 0;
            gpu_run r_all;
            llama_context * c = ok && f16_ok ? make_ctx(m_gpu, o_all) : nullptr;
            const bool ok_all = c != nullptr && gpu_script(c, toks, alt, mc.can_shift, r_all);
            llama_free(c);
            CHECK(!(ok && f16_ok) || ok_all, "--gpu: %s: the tail over the whole context failed", what);
            if (ok_all) {
                gpu_compare_exact(what, r_all, r[2], f16_short);
            }
        }

        if (!more) {
            continue;
        }

        // the layer split: half the layers on the CPU (their cache and attention there too)
        {
            gpu_run r[4];
            llama_model * mods[4] = { m_cpu, m_split, m_split, m_cpu };
            const ctx_opts * opts[4] = { &o, &o, &o_plain, &o_plain };
            bool ok = true;
            for (int i = 0; i < 4 && ok; ++i) {
                llama_context * c = make_ctx(mods[i], *opts[i]);
                ok = c != nullptr && gpu_script(c, toks, alt, mc.can_shift, r[i]);
                llama_free(c);
            }
            snprintf(what, sizeof(what), "%s/%s tail 16, layer split", ggml_type_name(tk), ggml_type_name(tv));
            CHECK(ok, "--gpu: %s: context creation or decode failed", what);
            if (ok) {
                gpu_compare(what, r[0], r[1], r[2], r[3]);
            }
        }

        // the long run: n_ctx 6144, tail 1024, head 128, ubatches of 1024
        {
            ctx_opts ol = o;
            ol.kv_tail  = 1024;
            ol.kv_head  = 128;
            ol.n_ctx    = 6144;
            ol.n_batch  = 1024;
            ol.n_ubatch = 1024;
            ctx_opts ol_plain = ol;
            ol_plain.kv_tail = 0;

            gpu_run r[4];
            llama_model * mods[4] = { m_cpu, m_gpu, m_gpu, m_cpu };
            const ctx_opts * opts[4] = { &ol, &ol, &ol_plain, &ol_plain };
            bool ok = true;
            for (int i = 0; i < 4 && ok; ++i) {
                llama_context * c = make_ctx(mods[i], *opts[i]);
                ok = c != nullptr && gpu_script_long(c, toks_long, r[i]);
                llama_free(c);
            }
            snprintf(what, sizeof(what), "%s/%s tail 1024, 5135 positions", ggml_type_name(tk), ggml_type_name(tv));
            CHECK(ok, "--gpu: %s: context creation or decode failed", what);
            if (ok) {
                gpu_compare(what, r[0], r[1], r[2], r[3]);
            }

            ctx_opts ol_all = ol;
            ol_all.kv_tail = (int32_t) ol.n_ctx;
            ol_all.kv_head = 0;
            gpu_run r_all;
            llama_context * c = ok && f16_ok ? make_ctx(m_gpu, ol_all) : nullptr;
            const bool ok_all = c != nullptr && gpu_script_long(c, toks_long, r_all);
            llama_free(c);
            CHECK(!(ok && f16_ok) || ok_all, "--gpu: %s: the tail over the whole context failed", what);
            if (ok_all) {
                gpu_compare_exact(what, r_all, r[2], f16_long);
            }
        }
    }

    llama_model_free(m_cpu);
    llama_model_free(m_gpu);
    llama_model_free(m_split);
}

// --gpu: the start-up refusals that need a device which does not take the tail op. A llama model with head size 96 (the
// fixture's metadata, 192-wide embeddings over 2 heads; 96 holds whole q8_0 blocks), every layer on the GPU: the CUDA
// tail passes have no combine kernel for 96, so the op would run on the CPU with its cache on the GPU: refused at start-up
// (llama-context.cpp), with -fa on and with -fa auto alike (a quantized V cache, which a tail needs, turns flash attention
// on without the automatic check); without the tail the same model and cache work.
static std::string g_last_error;

static void log_capture(ggml_log_level level, const char * text, void * ud) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        g_last_error += text;
    }
    log_quiet(level, text, ud);
}

static void fill_normal_01(struct ggml_tensor * t, void * ud) {
    std::mt19937 & rng = *(std::mt19937 *) ud;
    std::normal_distribution<float> nd(0.0f, 0.1f);
    std::vector<float> v(ggml_nelements(t));
    for (auto & x : v) {
        x = nd(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            h[i] = ggml_fp32_to_fp16(v[i]);
        }
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    }
}

static void run_refusals_gpu(const std::string & dir) {
    printf("llama with head size 96, GPU: start-up refusals\n");

    gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * src = gguf_init_from_file((dir + "/llama-dense.gguf").c_str(), ip);
    if (!src) {
        CHECK(false, "cannot read llama-dense.gguf");
        return;
    }
    gguf_context * meta = gguf_init_empty();
    gguf_set_kv(meta, src);
    gguf_free(src);
    gguf_set_val_u32(meta, "llama.embedding_length",       192);
    gguf_set_val_u32(meta, "llama.attention.head_count",    2);
    gguf_set_val_u32(meta, "llama.attention.head_count_kv", 2);
    gguf_set_val_u32(meta, "llama.attention.key_length",   96);
    gguf_set_val_u32(meta, "llama.attention.value_length", 96);
    gguf_set_val_u32(meta, "llama.rope.dimension_count",   96);

    llama_model_params mp = llama_model_default_params();
    static ggml_backend_dev_t devs[2] = { nullptr, nullptr };
    devs[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    mp.devices           = devs;
    mp.n_gpu_layers      = 999;
    mp.progress_callback = silent_progress;
    std::mt19937 rng(96);
    llama_model * model = devs[0] ? llama_model_init_from_user(meta, fill_normal_01, &rng, mp) : nullptr;
    gguf_free(meta);
    if (!model) {
        CHECK(false, "--gpu: cannot create the head-size-96 model");
        return;
    }

    llama_log_set(log_capture, nullptr);

    ctx_opts o;
    o.type_k  = GGML_TYPE_Q8_0;
    o.type_v  = GGML_TYPE_Q8_0;
    o.kv_tail = 16;
    o.kv_head = 4;

    // -fa on: the op would be scheduled on the CPU with its cache on the GPU
    g_last_error.clear();
    llama_context * c1 = make_ctx(model, o);
    CHECK(c1 == nullptr, "--gpu: head size 96 with the tail and -fa on was accepted");
    CHECK(g_last_error.find("would run on the CPU") != std::string::npos, "--gpu: unexpected refusal text: %s", g_last_error.c_str());
    printf("  -fa on: %s", c1 ? "accepted\n" : g_last_error.c_str());
    llama_free(c1);

    // -fa auto: a quantized V cache turns flash attention on without the automatic check, so the same refusal
    g_last_error.clear();
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256;
    cp.n_batch         = 256;
    cp.n_ubatch        = 16;
    cp.type_k          = GGML_TYPE_Q8_0;
    cp.type_v          = GGML_TYPE_Q8_0;
    cp.kv_tail         = 16;
    cp.kv_head         = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    llama_context * c2 = llama_init_from_model(model, cp);
    CHECK(c2 == nullptr, "--gpu: head size 96 with the tail and -fa auto was accepted");
    CHECK(g_last_error.find("would run on the CPU") != std::string::npos && g_last_error.find("head size 96") != std::string::npos,
            "--gpu: unexpected refusal text: %s", g_last_error.c_str());
    printf("  -fa auto: %s", c2 ? "accepted\n" : g_last_error.c_str());
    llama_free(c2);

    // without the tail the same model and cache work
    o.kv_tail = 0;
    llama_context * c3 = make_ctx(model, o);
    CHECK(c3 != nullptr, "--gpu: head size 96 without the tail failed as well");
    if (c3) {
        const std::vector<llama_token> t = make_tokens(8, llama_vocab_n_tokens(llama_model_get_vocab(model)), 3);
        CHECK(decode(c3, t, 0, 8, 0, 0, 8, nullptr), "--gpu: head size 96 without the tail: decode failed");
    }
    llama_free(c3);

    llama_log_set(log_quiet, nullptr);
    llama_model_free(model);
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
    g_convert_indexer = mc.qsa;

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const std::vector<llama_token> toks = make_tokens(120, n_vocab, 42);
    const std::vector<llama_token> toks_long = make_tokens(640, n_vocab, 43);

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
            o_turbo.type_k = t;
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
                // the separation checks of this test need a cache that matters to the logits: on weights where even
                // a turbo3 cache hardly moves them, a window one position longer moves them by little more than the
                // F32 rounding of the logits, and those checks cannot tell an off-by-one window from the right one
                // (measured over 60 seeds of the fixture: every seed with this above 1e-4 passed, every failing seed
                // was below it)
                CHECK(g_k_sensitive || t != GGML_TYPE_TURBO3_0 || d_turbo >= 1e-4,
                        "(a) a turbo3 cache moves this model's logits by only %.3e: the KV cache hardly matters to them "
                        "with these weights, so the checks below cannot resolve the tail; generate the models with the "
                        "fixed seed of tests/CMakeLists.txt (kv-tail-base-models), and if that seed already is in use, "
                        "pick another one there: the weights a seed gives depend on the C++ standard library "
                        "(std::normal_distribution), so a seed that passes with one library can fail with another",
                        d_turbo);
                // the absolute ceiling: about 3.5x above the fixture's largest measured value (5.8e-5, see the header),
                // for other CPUs and their dot product order; the relative rule carries the check
                CHECK((g_k_sensitive || d_tail <= 2e-4) && d_tail*100 <= d_turbo,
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
        o.type_k = t;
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
            // over the 33 of 60 fixture seeds that pass the check of (a) above: 8e-8 to 1e-5 against the reference,
            // while a window one position longer moves the logits at least 8.8 times further. So: a ceiling well
            // above the noise, and the separation from an off-by-one window as the real criterion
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
        o.type_k  = t;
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
        o.type_k  = GGML_TYPE_Q4_0;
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
            o.type_k   = GGML_TYPE_Q8_0;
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

    // (g) per sequence, and the warning's rate limit: two sequences in one unified cache, sequence 0 at positions 0..39
    // and sequence 1 at 0..15. Eight rounds of: sequence 0 rolled back to 20 (deeper than the reserve), one token of
    // sequence 1 (none of its window rows misses a copy, and it must not clear the count of sequence 0), then positions
    // 20..27 of sequence 0 one at a time: the 28 rows of the single-sequence case above every round (positions 13..19
    // lost their copies before the first round and never get them back). The warning repeats only when the running
    // total has doubled since the last one: totals 7, 35, 63, 91, .., 203 at the first token of each round against
    // thresholds 0, 14, 70, 70, 182, .., 182, so rounds 1, 2, 4 and 8 warn.
    if (mc.can_shift) {
        ctx_opts o;
        o.type_k          = GGML_TYPE_Q4_0;
        o.type_v          = GGML_TYPE_Q4_0;
        o.kv_tail         = 8;
        o.kv_head         = 3;
        o.kv_tail_reserve = 4;
        o.n_seq           = 2;
        llama_context * c = make_ctx(model, o);
        CHECK(c != nullptr, "(g) context creation failed");
        if (c) {
            llama_memory_t mem = llama_get_memory(c);
            CHECK(decode(c, toks, 0, 40, 0, 0, 16, nullptr) && decode(c, toks, 40, 56, 0, 1, 16, nullptr), "(g) prompt decode failed");
            const int want_warn[8] = { 1, 1, 0, 1, 0, 0, 0, 1 };
            std::string counts;
            std::string warns;
            bool counts_ok = true;
            bool warns_ok  = true;
            bool other_ok  = true;
            for (int r = 0; r < 8; ++r) {
                CHECK(llama_memory_seq_rm(mem, 0, 20, -1), "(g) rollback refused");
                const int w0 = g_warn_missed;
                CHECK(decode(c, toks, 56 + r, 57 + r, 16 + r, 1, 1, nullptr), "(g) decode of sequence 1 failed");
                other_ok = other_ok && llama_kv_tail_missed(c) == 0;
                const uint64_t t0 = llama_kv_tail_missed_total(c);
                CHECK(decode(c, toks, 60, 68, 20, 0, 1, nullptr), "(g) decode of sequence 0 failed");
                const uint64_t n = llama_kv_tail_missed_total(c) - t0;
                const int      w = g_warn_missed - w0;
                counts += (r ? " " : "") + std::to_string(n);
                warns  += (r ? " " : "") + std::to_string(w);
                counts_ok = counts_ok && n == 28;
                warns_ok  = warns_ok && w == want_warn[r];
            }
            printf("  (g) two sequences, 8 deep rollbacks of sequence 0 with a token of sequence 1 in between: rows without "
                    "copy %s, warnings %s\n", counts.c_str(), warns.c_str());
            CHECK(counts_ok, "(g) per round, rows without copy %s, expected 28 each (the count of sequence 0 lost after a "
                    "ubatch of sequence 1?)", counts.c_str());
            CHECK(other_ok, "(g) the ubatch of sequence 1 counted rows without copy");
            CHECK(warns_ok, "(g) warnings per round %s, expected 1 1 0 1 0 0 0 1", warns.c_str());
        }
        llama_free(c);
    }

    const double tol_ref      = 1e-4;
    const double contrast_ref = 5.0;

    // (h) per-sequence streams: (c) on sequence 0 in stream 0; a cross-stream seq_cp to sequence 1 (stream 1) whose
    // exact rows are copied with the stream; a state round trip of sequence 1 alone
    {
        ctx_opts o;
        o.type_k  = mc.k_ref_test;
        o.type_v  = mc.v_ref_test;
        o.kv_tail = 8;
        o.kv_head = 3;
        o.n_seq   = 2;
        o.unified = false;
        // the reference with the same streams: a sequence state of a split cache carries every stream
        ctx_opts o_ref;
        o_ref.n_seq   = 2;
        o_ref.unified = false;
        ctx_opts o_f16 = o_ref;
        llama_context * c   = make_ctx(model, o);
        llama_context * ref = make_ctx(model, o_ref);
        llama_context * f16 = make_ctx(model, o_f16);
        CHECK(c && ref && f16, "(h) context creation failed");
        if (c && ref) {
            const tail_rule rule = { 0, 8, 3 };
            llama_memory_t mem = llama_get_memory(c);
            CHECK(decode(c, toks, 0, 20, 0, 0, 16, nullptr), "(h) prompt decode failed");
            check_against_reference(c, ref, toks, 20, 30, 20, rule, "(h) stream 0", tol_ref, contrast_ref);

            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            // the copy of the stream (cells, quantized and exact rows) happens with the next graph
            CHECK(decode(c, toks, 40, 41, 30, 1, 1, nullptr), "(h) decode in sequence 1 failed");
            const uint32_t used1 = llama_kv_tail_used(c, 1);
            check_against_reference(c, ref, toks, 41, 49, 31, rule, "(h) stream 1 after a cross-stream seq_cp", tol_ref, contrast_ref, nullptr, 1);

            const std::vector<uint8_t> st1 = get_seq_state(c, 1);
            llama_memory_seq_rm(mem, 1, -1, -1);
            CHECK(llama_state_seq_set_data(c, st1.data(), st1.size(), 1) == st1.size(), "(h) restoring sequence 1 failed");
            check_against_reference(c, ref, toks, 49, 57, 39, rule, "(h) stream 1 after a state round trip", tol_ref, contrast_ref, nullptr, 1);
            printf("  (h) streams: %u exact rows in stream 1 after the copy, %u in stream 0\n", used1, llama_kv_tail_used(c, 0));
            CHECK(used1 > 0, "(h) the cross-stream copy left no exact rows in stream 1");
            // sequence 0 is untouched by all of it
            check_against_reference(c, ref, toks, 60, 64, 30, rule, "(h) stream 0 afterwards", tol_ref, 0.0);

            // the exact rows of stream 1 (copied across streams, then restored) hold the rows an F16 cache computes
            std::vector<llama_token> seq1(toks.begin(), toks.begin() + 30);
            seq1.insert(seq1.end(), toks.begin() + 40, toks.begin() + 41);
            seq1.insert(seq1.end(), toks.begin() + 41, toks.begin() + 57);
            // in the same ubatches as the tail context (a matmul over 16 rows may round differently from one over 1)
            CHECK(decode(f16, seq1, 0, 20, 0, 0, 16, nullptr) && decode(f16, seq1, 20, seq1.size(), 20, 0, 1, nullptr), "(h) F16 decode failed");
            check_exact_rows(c, 1, f16, "(h) stream 1 exact rows");
        }
        llama_free(c);
        llama_free(ref);
        llama_free(f16);
    }

    // (i) per query, not per batch: 48 tokens as one prompt in ubatches of 16 against the same tokens one at a time
    {
        ctx_opts o;
        o.type_k  = mc.k_ref_test;
        o.type_v  = mc.v_ref_test;
        o.kv_tail = 8;
        o.kv_head = 3;
        ctx_opts o_plain = o;
        o_plain.kv_tail = 0;
        llama_context * c_b = make_ctx(model, o);
        llama_context * c_t = make_ctx(model, o);
        llama_context * c_p = make_ctx(model, o_plain);
        CHECK(c_b && c_t && c_p, "(i) context creation failed");
        if (c_b && c_t && c_p) {
            std::vector<std::vector<float>> lb, lt, lp;
            bool ok = decode(c_b, toks, 0, 48, 0, 0, 48, &lb);
            ok = ok && decode(c_t, toks, 0, 48, 0, 0, 1, &lt);
            ok = ok && decode(c_p, toks, 0, 48, 0, 0, 1, &lp);
            CHECK(ok, "(i) decode failed");
            // the first N + M positions are exact either way; compare where the window matters
            std::vector<std::vector<float>> lb2(lb.begin() + 12, lb.end()), lt2(lt.begin() + 12, lt.end()), lp2(lp.begin() + 12, lp.end());
            const double d_bt = max_rel_diff(lb2, lt2);
            const double d_tp = max_rel_diff(lt2, lp2);
            printf("  (i) prompt in ubatches vs token by token: %.2e (the tail changes the logits by %.2e)\n", d_bt, d_tp);
            CHECK(d_bt <= tol_ref, "(i) batched and token-by-token logits differ by %.3e", d_bt);
            CHECK(d_tp >= contrast_ref*d_bt, "(i) the tail's effect (%.3e) is not well above the batching difference (%.3e)", d_tp, d_bt);
        }
        llama_free(c_b);
        llama_free(c_t);
        llama_free(c_p);
    }

    // (j) a long run: S = 256 slots for n_ctx 1024, 600 positions (the slots recycle more than twice), then (c); two
    // sequences in a unified cache, both far past their windows, then (c) on each
    {
        ctx_opts o;
        o.type_k  = mc.k_ref_test;
        o.type_v  = mc.v_ref_test;
        o.kv_tail = 8;
        o.kv_head = 3;
        o.n_ctx   = 1024;
        ctx_opts o_ref;
        o_ref.n_ctx = 1024;
        llama_context * c   = make_ctx(model, o);
        llama_context * ref = make_ctx(model, o_ref);
        llama_context * f16 = make_ctx(model, o_ref);
        CHECK(c && ref && f16, "(j) context creation failed");
        if (c && ref && f16) {
            CHECK(llama_kv_tail_slots(c) == 256, "(j) %u slots, expected 256", llama_kv_tail_slots(c));
            CHECK(decode(c, toks_long, 0, 600, 0, 0, 16, nullptr), "(j) decode failed");
            // 600 positions back, a window one position longer hardly moves these models' logits (the weights of
            // one row among 600), so no separation is required here; the slot contents are checked directly below
            check_against_reference(c, ref, toks_long, 600, 612, 600, { 0, 8, 3 }, "(j) after 600 positions", tol_ref, 0.0);
            CHECK(llama_kv_tail_missed_total(c) == 0, "(j) %llu rows inside a window had no copy", (unsigned long long) llama_kv_tail_missed_total(c));
            // in the same ubatches as the tail context (a matmul over 16 rows may round differently from one over 1)
            CHECK(decode(f16, toks_long, 0, 600, 0, 0, 16, nullptr) && decode(f16, toks_long, 600, 612, 600, 0, 1, nullptr), "(j) F16 decode failed");
            check_exact_rows(c, 0, f16, "(j) exact rows after 612 positions");
        }
        llama_free(c);
        llama_free(f16);

        ctx_opts o2 = o;
        o2.n_seq = 2;
        llama_context * c2 = make_ctx(model, o2);
        CHECK(c2 != nullptr, "(j) context creation failed");
        if (c2 && ref) {
            // interleaved ubatches of the two sequences, 160 positions each
            bool ok = true;
            for (int b = 0; b < 10 && ok; ++b) {
                ok = decode(c2, toks_long, 16*b, 16*b + 16, 16*b, 0, 16, nullptr) &&
                     decode(c2, toks_long, 300 + 16*b, 300 + 16*b + 16, 16*b, 1, 16, nullptr);
            }
            CHECK(ok, "(j) decode of two sequences failed");
            check_against_reference(c2, ref, toks_long, 160, 168, 160, { 0, 8, 3 }, "(j) two sequences, sequence 0", tol_ref, 0.0, nullptr, 0);
            check_against_reference(c2, ref, toks_long, 460, 468, 160, { 0, 8, 3 }, "(j) two sequences, sequence 1", tol_ref, 0.0, nullptr, 1);
            CHECK(llama_kv_tail_missed_total(c2) == 0, "(j) %llu rows inside a window had no copy", (unsigned long long) llama_kv_tail_missed_total(c2));
        }
        llama_free(c2);
        llama_free(ref);
    }

    // (k) rows sharing a position (M-RoPE: text tokens of one batch may share a position): 300 tokens at position 20 in
    // ubatches of 16 fill the 256 slots; the oldest rows outside the current ubatch give up their copies (logged), the
    // rows inside the window without a copy are counted, and the next tokens still match the reference, which reads
    // exactly those rows quantized
    if (mc.mrope) {
        ctx_opts o;
        o.type_k          = mc.k_ref_test;
        o.type_v          = mc.v_ref_test;
        o.kv_tail         = 8;
        o.kv_head         = 3;
        o.kv_tail_reserve = 4;
        o.n_ctx           = 1024;
        o.n_batch         = 512;
        ctx_opts o_ref;
        o_ref.n_ctx   = 1024;
        o_ref.n_batch = 512;
        llama_context * c   = make_ctx(model, o);
        llama_context * ref = make_ctx(model, o_ref);
        CHECK(c && ref, "(k) context creation failed");
        if (c && ref) {
            CHECK(decode(c, toks_long, 0, 20, 0, 0, 16, nullptr), "(k) prompt decode failed");
            // one batch, every token at position 20
            llama_batch batch = llama_batch_init(300, 0, 1);
            for (int i = 0; i < 300; ++i) {
                batch.token[i]     = toks_long[20 + i];
                batch.pos[i]       = 20;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = i == 299;
            }
            batch.n_tokens = 300;
            const int ret = llama_decode(c, batch);
            llama_batch_free(batch);
            CHECK(ret == 0, "(k) the batch at one position failed (%d)", ret);
            const uint64_t missed = llama_kv_tail_missed_total(c);
            int n_ref_missing = 0;
            check_against_reference(c, ref, toks_long, 400, 404, 21, { 0, 8, 3 }, "(k) after 300 rows at one position", tol_ref, 0.0, &n_ref_missing);
            printf("  (k) rows at one position: %llu rows inside the window counted without a copy, the reference found "
                    "rows without one (%d per layer and K/V over 4 tokens), %u exact rows\n", (unsigned long long) missed,
                    n_ref_missing, llama_kv_tail_used(c, 0));
            CHECK(missed > 0, "(k) no row lost its copy although 300 rows shared a position");
            CHECK(n_ref_missing > 0, "(k) the reference found no row without a copy");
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

        // one side exact, the other quantized
        for (const auto & [tk, tv] : { std::pair<ggml_type, ggml_type>{ GGML_TYPE_F16, GGML_TYPE_Q4_0 },
                                       std::pair<ggml_type, ggml_type>{ GGML_TYPE_Q8_0, GGML_TYPE_F16 },
                                       std::pair<ggml_type, ggml_type>{ GGML_TYPE_Q4_0, GGML_TYPE_BF16 } }) {
            ctx_opts om;
            om.type_k  = tk;
            om.type_v  = tv;
            om.kv_tail = 16;
            llama_context * cm = make_ctx(model, om);
            CHECK(cm == nullptr, "--kv-tail with %s K and %s V was accepted", ggml_type_name(tk), ggml_type_name(tv));
            llama_free(cm);
        }
        printf("  refused: no flash attention, F16 K and V, one side exact and the other quantized\n");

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
        { "llama-dense.gguf",   "llama (plain KV cache)",              true,  false, false,
          GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 },
        // hybrid: recurrent state + attention cache (M-RoPE: no in-place shift)
        { "qwen35-dense.gguf",  "qwen35 (hybrid)",                     false, false, true,
          GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 },
        // hybrid-idx: the indexer pool follows the K type (its keys are converted for the reference, see make_ref_state)
        { "qwen4exp-moe.gguf",  "qwen4exp (hybrid-idx, QSA)",          false, true,  false,
          GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 },
    };

    for (const auto & mc : cases) {
        if (gpu) {
            run_model_gpu(dir, mc);
        } else {
            run_model(dir, mc);
        }
    }
    if (gpu) {
        run_refusals_gpu(dir);
        // the tail passes' stream-k scratch is reserved behind dst; the pool fallback logs once per process
        printf("stream-k scratch of the tail passes taken from the pool: %s\n", g_warn_scratch == 0 ? "never" : "YES");
        CHECK(g_warn_scratch == 0, "--gpu: a tail pass took its stream-k scratch from the pool (under-reserved)");
    }

    llama_backend_free();

    printf("%s\n", g_fail == 0 ? "OK" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}

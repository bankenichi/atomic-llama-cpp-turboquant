// llama_tensor_stream (the reader behind --lazy-mode stream) against the bytes it must return.
//
//   test-tensor-stream [DIR]
//
// Writes DIR/tensor-stream.bin (DIR: the current directory by default): a 777-byte header, then a table of 230,001
// rows of 90 bytes (the row width of Flash-Next's IQ4_NL n-gram table; 20.7 MB, so single rows straddle the 4 KiB read
// blocks and long runs straddle the 1 MiB read cap), each byte a function of its row and column; the table ends at the
// end of the file. With 1 and 16 read threads and with no cache, a cache of a few rows and a 64 MiB cache (about
// 435,000 rows: more than one 65,536-row chunk of the cache), the rows that read_rows() copies must equal the bytes
// computed for them in
//   - calls of 250 random rows, unsorted, with repeats (few: unbuffered random reads from a hard disk take ~9 ms each);
//   - a run of 30,000 consecutive rows in reverse order (2.7 MB: several merged reads of at most 1 MiB);
//   - the last rows of the table (the read of whole blocks past the end of the file comes back short);
//   - a sweep over 100,000 distinct rows and a re-read of the first 70,000 (with the 64 MiB cache all of them hits,
//     the later ones from the cache's second chunk; without a cache none);
//   - two threads calling read_rows() on one stream at once.
// The statistics must add up (hits + misses = lookups), the cache must evict the least recently used row (a cache of
// three rows), and llama_stream_stage::gather() must stage each distinct row once and rewrite the lookups to it.
// Reading ahead (prefetch_rows): right bytes, no row read twice when it races reads on demand from another thread,
// a stream destroyed with a request waiting or a read in flight, and nothing read ahead without a cache, beyond the
// cache's size or with LLAMA_LAZY_STREAM_PREFETCH=0.
// The stream's source is compiled into this test (its two libllama helpers are defined below), so it links ggml only.
#include "../src/llama-tensor-stream.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

// the libllama helpers the stream's source uses
void llama_log_internal(ggml_log_level level, const char * fmt, ...) {
    if (level != GGML_LOG_LEVEL_ERROR && level != GGML_LOG_LEVEL_WARN && !getenv("TEST_TENSOR_STREAM_VERBOSE")) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
}

std::string format(const char * fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    const int n = vsnprintf(nullptr, 0, fmt, ap);
    std::string s(n > 0 ? n : 0, '\0');
    if (n > 0) {
        vsnprintf(&s[0], (size_t) n + 1, fmt, ap2);
    }
    va_end(ap2);
    va_end(ap);
    return s;
}

static int g_failures = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fprintf(stderr, "\n"); g_failures++; } } while (0)

static const size_t  HEADER   = 777;
static const size_t  ROW_SIZE = 90;
static const int64_t N_ROWS   = 230001;

static uint8_t byte_of(int64_t row, size_t col) {
    const uint64_t h = (uint64_t) row * 0x9E3779B97F4A7C15ull;
    return (uint8_t) ((h >> (8 * (col % 8))) ^ (uint64_t) (col * 31));
}

static bool write_file(const std::string & path) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        return false;
    }
    std::vector<uint8_t> buf(HEADER, 0xAB);
    bool ok = fwrite(buf.data(), 1, buf.size(), f) == buf.size();
    buf.resize(ROW_SIZE);
    for (int64_t r = 0; ok && r < N_ROWS; ++r) {
        for (size_t c = 0; c < ROW_SIZE; ++c) {
            buf[c] = byte_of(r, c);
        }
        ok = fwrite(buf.data(), 1, ROW_SIZE, f) == ROW_SIZE;
    }
    return fclose(f) == 0 && ok;
}

// the number of rows of dst that differ from the bytes of rows[]
static size_t n_wrong(const std::vector<int32_t> & rows, const std::vector<uint8_t> & dst) {
    size_t bad = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        for (size_t c = 0; c < ROW_SIZE; ++c) {
            if (dst[i*ROW_SIZE + c] != byte_of(rows[i], c)) {
                bad++;
                break;
            }
        }
    }
    return bad;
}

static size_t read_check(llama_tensor_stream & s, const std::vector<int32_t> & rows) {
    std::vector<uint8_t> dst(rows.size()*ROW_SIZE, 0);
    s.read_rows(rows.data(), rows.size(), dst.data());
    return n_wrong(rows, dst);
}

static void run_case(const std::string & path, int n_threads, size_t cache_size, const char * label) {
    llama_tensor_stream::config cfg;
    cfg.cache_size = cache_size;
    cfg.n_threads  = n_threads;
    llama_tensor_stream s("test", path, HEADER, ROW_SIZE, N_ROWS, cfg);

    std::mt19937 rng(42 + n_threads);
    std::uniform_int_distribution<int32_t> dist(0, (int32_t) N_ROWS - 1);

    // progress on stderr, so that a hang shows where it is
    auto phase = [&](const char * what) { fprintf(stderr, "[%s] %s\n", label, what); fflush(stderr); };

    // random calls, unsorted, with repeats
    phase("random calls");
    size_t bad = 0;
    for (int call = 0; call < 4; ++call) {
        std::vector<int32_t> rows(250);
        for (size_t i = 0; i < rows.size(); ++i) {
            rows[i] = (i % 7 == 3) ? rows[i/2] : dist(rng);
        }
        bad += read_check(s, rows);
    }
    CHECK(bad == 0, "%s: %zu wrong rows in the random calls", label, bad);

    // a long run in reverse order: several merged reads of at most 1 MiB
    phase("a long run");
    {
        std::vector<int32_t> rows;
        for (int32_t r = 129999; r >= 100000; --r) {
            rows.push_back(r);
        }
        const auto st0 = s.get_stats();
        bad = read_check(s, rows);
        const auto st1 = s.get_stats();
        CHECK(bad == 0, "%s: %zu wrong rows in the run", label, bad);
        if (st1.n_misses > st0.n_misses) {
            const uint64_t reads = st1.n_reads - st0.n_reads;
            const uint64_t bytes = st1.n_bytes - st0.n_bytes;
            CHECK(reads >= 3 && bytes / reads <= (1u << 20), "%s: the run's misses took %llu reads of %llu bytes, expected "
                  "several reads of at most 1 MiB", label, (unsigned long long) reads, (unsigned long long) bytes);
        }
    }

    // the end of the file
    phase("the end of the file");
    {
        std::vector<int32_t> rows;
        for (int64_t r = N_ROWS - 5; r < N_ROWS; ++r) {
            rows.push_back((int32_t) r);
        }
        bad = read_check(s, rows);
        CHECK(bad == 0, "%s: %zu wrong rows at the end of the file", label, bad);
    }

    // a sweep over the 90,001 distinct rows from 140,000 up, then the first 70,000 of them again
    phase("a sweep");
    {
        for (int32_t r0 = 140000; r0 < 240000 && r0 < N_ROWS; r0 += 5000) {
            std::vector<int32_t> rows;
            for (int32_t r = r0; r < r0 + 5000 && r < N_ROWS; ++r) {
                rows.push_back(r);
            }
            bad += read_check(s, rows);
        }
        const auto st0 = s.get_stats();
        for (int32_t r0 = 140000; r0 < 210000; r0 += 5000) {
            std::vector<int32_t> rows;
            for (int32_t r = r0; r < r0 + 5000; ++r) {
                rows.push_back(r);
            }
            bad += read_check(s, rows);
        }
        const auto st1 = s.get_stats();
        CHECK(bad == 0, "%s: %zu wrong rows in the sweep", label, bad);
        const uint64_t hits = st1.n_hits - st0.n_hits;
        if (cache_size == 0) {
            CHECK(hits == 0, "%s: %llu cache hits without a cache", label, (unsigned long long) hits);
        } else if (s.cache_capacity() >= 200000) {
            CHECK(hits == 70000, "%s: %llu of the 70,000 re-read rows from the cache, expected all", label,
                  (unsigned long long) hits);
            CHECK(s.cache_rows() > 65536, "%s: the cache holds %zu rows, expected more than one chunk", label, s.cache_rows());
        }
    }

    // two threads at once
    phase("two threads");
    {
        std::atomic<size_t> bad2{0};
        auto worker = [&](unsigned seed) {
            std::mt19937 r2(seed);
            for (int call = 0; call < 3; ++call) {
                std::vector<int32_t> rows(60);
                for (auto & r : rows) {
                    r = dist(r2);
                }
                bad2 += read_check(s, rows);
            }
        };
        std::thread t1(worker, 1u), t2(worker, 2u);
        t1.join();
        t2.join();
        CHECK(bad2 == 0, "%s: %zu wrong rows with two threads", label, bad2.load());
    }

    const auto st = s.get_stats();
    CHECK(st.n_hits + st.n_misses == st.n_lookups, "%s: hits + misses != lookups", label);
    CHECK(s.cache_rows() <= s.cache_capacity(), "%s: the cache holds %zu rows, more than its %zu", label, s.cache_rows(),
          s.cache_capacity());
    printf("  %-28s %llu lookups, %llu hits, %llu rows in %llu reads (%.1f MiB), cache %zu of %zu rows, %s\n", label,
           (unsigned long long) st.n_lookups, (unsigned long long) st.n_hits, (unsigned long long) st.n_misses,
           (unsigned long long) st.n_reads, st.n_bytes/1048576.0, s.cache_rows(), s.cache_capacity(),
           s.unbuffered() ? "unbuffered" : "buffered");
}

static void lru_case(const std::string & path) {
    llama_tensor_stream::config cfg;
    cfg.cache_size = 3*(ROW_SIZE + 64); // three rows with the bookkeeping charge
    cfg.n_threads  = 2;
    llama_tensor_stream s("test", path, HEADER, ROW_SIZE, N_ROWS, cfg);
    CHECK(s.cache_capacity() == 3, "lru: a cache of %zu rows, expected 3", s.cache_capacity());

    // (row, expected hit)
    const std::pair<int32_t, bool> seq[] = {
        { 1, false }, { 2, false }, { 3, false }, // cache 3 2 1 (most recent first)
        { 1, true  },                             // 1 3 2
        { 4, false },                             // 4 1 3: 2 evicted
        { 3, true  },                             // 3 4 1
        { 2, false },                             // 2 3 4: 1 evicted
        { 1, false },                             // 1 2 3: 4 evicted
        { 3, true  },
    };
    size_t bad = 0;
    for (const auto & [row, hit] : seq) {
        const auto st0 = s.get_stats();
        bad += read_check(s, { row });
        const auto st1 = s.get_stats();
        CHECK((st1.n_hits - st0.n_hits == 1) == hit, "lru: row %d was %s, expected %s", row,
              st1.n_hits > st0.n_hits ? "a hit" : "a miss", hit ? "a hit" : "a miss");
    }
    CHECK(bad == 0, "lru: %zu wrong rows", bad);
    printf("  %-28s %s\n", "LRU order (3 rows)", g_failures ? "see failures" : "as expected");
}

static void stage_case(const std::string & path) {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) {
        ggml_backend_load_all();
        cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    CHECK(cpu != nullptr, "stage: no CPU device");
    if (!cpu) {
        return;
    }

    // the table's metadata: 160 IQ4_NL values a row are 90 bytes
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * table = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ4_NL, 160, N_ROWS);
    ggml_set_name(table, "table");
    CHECK(ggml_row_size(table->type, table->ne[0]) == ROW_SIZE, "stage: unexpected row size");

    llama_tensor_stream::config cfg;
    cfg.cache_size = 1u << 20;
    llama_tensor_stream s("table", path, HEADER, ROW_SIZE, N_ROWS, cfg);

    llama_stream_stage stage;
    stage.init(table, 16, ggml_backend_dev_buffer_type(cpu));
    CHECK(stage.tensor && stage.tensor->ne[1] == 16 && stage.tensor->type == GGML_TYPE_IQ4_NL, "stage: wrong stage tensor");
    CHECK(ggml_backend_buffer_get_usage(stage.tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
          "stage: the stage buffer is not marked as weights");

    std::vector<int32_t> rows = { 5, 9, 5, 200000, 9, 0, 230000 };
    const std::vector<int32_t> orig = rows;
    stage.gather(s, rows.data(), rows.size());

    // distinct rows in row order: 0 5 9 200000 230000
    const std::vector<int32_t> expect = { 1, 2, 1, 3, 2, 0, 4 };
    CHECK(rows == expect, "stage: the lookups were not rewritten to the stage rows");
    size_t bad = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        const uint8_t * got = (const uint8_t *) stage.tensor->data + (size_t) rows[i]*ROW_SIZE;
        for (size_t c = 0; c < ROW_SIZE; ++c) {
            if (got[c] != byte_of(orig[i], c)) {
                bad++;
                break;
            }
        }
    }
    CHECK(bad == 0, "stage: %zu lookups see the wrong row", bad);
    CHECK(s.get_stats().n_lookups == 5, "stage: %llu rows requested, expected the 5 distinct ones",
          (unsigned long long) s.get_stats().n_lookups);
    printf("  %-28s %s\n", "stage gather", bad == 0 && rows == expect ? "as expected" : "see failures");
    ggml_free(ctx);
}

static void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) { setenv(name, value, 1); } else { unsetenv(name); }
#endif
}

// reading ahead (prefetch_rows): its rows are the file's, it races reads on demand without reading a row twice, a
// newer request replaces a waiting one, and the stream can be destroyed with a request waiting or a read in flight
static void prefetch_case(const std::string & path) {
    auto phase = [&](const char * what) { fprintf(stderr, "[read ahead] %s\n", what); fflush(stderr); };
    llama_tensor_stream::config cfg;
    cfg.cache_size = 16u << 20; // ~108,000 rows
    cfg.n_threads  = 16;

    auto run = [](int32_t first, int32_t n) {
        std::vector<int32_t> rows(n);
        for (int32_t i = 0; i < n; ++i) {
            rows[i] = first + i;
        }
        return rows;
    };

    // a read ahead, then the same rows on demand: right bytes, each row read once (ahead or on demand)
    phase("ahead, then on demand");
    {
        llama_tensor_stream s("test", path, HEADER, ROW_SIZE, N_ROWS, cfg);
        CHECK(s.prefetch_enabled(), "read ahead: off with a cache");
        const auto rows = run(1000, 2000);
        s.prefetch_rows(rows.data(), rows.size());
        const size_t bad = read_check(s, rows);
        const auto st = s.get_stats();
        CHECK(bad == 0, "read ahead: %zu wrong rows", bad);
        CHECK(st.n_misses + st.n_prefetch_rows == rows.size(), "read ahead: %llu on demand + %llu ahead, %zu rows",
              (unsigned long long) st.n_misses, (unsigned long long) st.n_prefetch_rows, rows.size());
    }

    // two threads: one reads ahead run after run, the other reads the same runs on demand
    phase("ahead and on demand at once");
    {
        llama_tensor_stream s("test", path, HEADER, ROW_SIZE, N_ROWS, cfg);
        const int n_runs = 20;
        std::atomic<size_t> bad{0};
        std::thread ahead([&] {
            for (int k = 0; k < n_runs; ++k) {
                const auto rows = run(20000 + 3000*k, 500);
                s.prefetch_rows(rows.data(), rows.size());
                std::this_thread::yield();
            }
        });
        std::thread demand([&] {
            for (int k = 0; k < n_runs; ++k) {
                bad += read_check(s, run(20000 + 3000*k, 500));
            }
        });
        ahead.join();
        demand.join();
        // a request still waiting finds its rows cached and reads nothing more
        const auto st = s.get_stats();
        CHECK(bad == 0, "read ahead: %zu wrong rows with two threads", bad.load());
        CHECK(st.n_misses + st.n_prefetch_rows == (uint64_t) n_runs*500, "read ahead with two threads: %llu on demand "
              "+ %llu ahead, %d distinct rows", (unsigned long long) st.n_misses, (unsigned long long) st.n_prefetch_rows,
              n_runs*500);
        CHECK(read_check(s, run(20000, 500)) == 0 && s.get_stats().n_misses == st.n_misses,
              "read ahead: the rows are not in the cache afterwards");
    }

    // destroyed with a request waiting or a read in flight: no hang, no crash
    phase("destroyed while reading ahead");
    for (int k = 0; k < 4; ++k) {
        llama_tensor_stream s("test", path, HEADER, ROW_SIZE, N_ROWS, cfg);
        const auto big = run(100000 + 20000*k, 20000);
        s.prefetch_rows(big.data(), big.size());
        if (k % 2) {
            const auto other = run(50000, 300);
            s.prefetch_rows(other.data(), other.size()); // replaces the first if it still waits
        }
    }

    // nothing is read ahead without a cache, beyond the cache's size, or when switched off
    phase("when it reads nothing");
    {
        llama_tensor_stream::config c0 = cfg;
        c0.cache_size = 0;
        llama_tensor_stream s0("test", path, HEADER, ROW_SIZE, N_ROWS, c0);
        CHECK(!s0.prefetch_enabled(), "read ahead: on without a cache");
        const auto rows = run(5000, 100);
        s0.prefetch_rows(rows.data(), rows.size());
        CHECK(read_check(s0, rows) == 0 && s0.get_stats().n_prefetch_rows == 0, "read ahead without a cache");

        llama_tensor_stream::config c1 = cfg;
        c1.cache_size = 2000; // ~12 rows
        llama_tensor_stream s1("test", path, HEADER, ROW_SIZE, N_ROWS, c1);
        s1.prefetch_rows(rows.data(), rows.size());
        CHECK(read_check(s1, rows) == 0 && s1.get_stats().n_prefetch_rows == 0, "read ahead larger than the cache");

        set_env("LLAMA_LAZY_STREAM_PREFETCH", "0");
        llama_tensor_stream s2("test", path, HEADER, ROW_SIZE, N_ROWS, cfg);
        set_env("LLAMA_LAZY_STREAM_PREFETCH", nullptr);
        CHECK(!s2.prefetch_enabled(), "read ahead: on with LLAMA_LAZY_STREAM_PREFETCH=0");
        s2.prefetch_rows(rows.data(), rows.size());
        CHECK(read_check(s2, rows) == 0 && s2.get_stats().n_prefetch_rows == 0, "read ahead switched off");
    }
    printf("  %-28s %s\n", "read ahead", g_failures == 0 ? "as expected" : "see failures");
}

int main(int argc, char ** argv) {
    ggml_time_init();
    const std::filesystem::path dir = argc > 1 ? argv[1] : ".";
    const std::string path = (dir / "tensor-stream.bin").string();
    if (!write_file(path)) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        return 1;
    }

    printf("rows of %zu bytes at offset %zu, %lld rows\n", ROW_SIZE, HEADER, (long long) N_ROWS);
    run_case(path, 1,  0,          "1 thread, no cache");
    run_case(path, 16, 0,          "16 threads, no cache");
    run_case(path, 16, 2000,       "16 threads, a few rows");
    run_case(path, 1,  64u << 20,  "1 thread, 64 MiB");
    run_case(path, 16, 64u << 20,  "16 threads, 64 MiB");
    lru_case(path);
    stage_case(path);
    prefetch_case(path);

    std::filesystem::remove(path);
    if (g_failures) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("OK\n");
    return 0;
}

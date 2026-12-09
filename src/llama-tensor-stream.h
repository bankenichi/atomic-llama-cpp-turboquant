#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Rows of a 2-D weight read from the model file on demand (LLAMA_LAZY_MODE_STREAM, `--lazy-mode stream`).
//
// Why: a table like Flash-Next's n-gram embedding (28.8 GB, IQ4_NL) is touched only a few rows per token. Mapped, its
// touched pages pile up in the process's working set and compete with the host-resident weights (CPU-placed experts),
// which the OS then evicts and pages back in during decode. Streamed, the table is never mapped or loaded: its rows are
// read with explicit positioned reads, unbuffered where the platform allows (Windows FILE_FLAG_NO_BUFFERING, Linux
// O_DIRECT, macOS F_NOCACHE), by a small pool of threads (parallel reads keep an NVMe busy), and a bounded LRU cache
// keeps the hot rows. The table's own memory is then the cache and nothing else.
//
// Exactness: the rows are copied in the file's storage type into a host "stage" tensor that takes the table's place in
// ggml_get_rows (llama_stream_stage below). The stage lives in a CPU buffer marked as weights, as the table's buffer
// is on the mapped path, so the scheduler places the gather on the same backend and the same kernel dequantizes the
// same bytes: outputs are bit-identical to the mapped path.
//
// Threads: read_rows() is serialized by a mutex, so several contexts of one model (a target and its MTP context, or
// a server's contexts) can share a stream.
struct llama_tensor_stream {
    struct config {
        size_t cache_size     = 0; // bytes for the row cache, bookkeeping included; 0 = no cache
        int    stats_interval = 0; // seconds between statistics lines in the log; 0 = only the summary at the end
        int    n_threads      = 0; // parallel reads; 0 = default (LLAMA_LAZY_STREAM_THREADS or 16)
    };

    struct stats {
        uint64_t n_calls    = 0; // read_rows() calls
        uint64_t n_lookups  = 0; // rows requested
        uint64_t n_hits     = 0; // rows served by the cache
        uint64_t n_misses   = 0; // rows read from the file
        uint64_t n_reads    = 0; // read operations (adjacent rows share one)
        uint64_t n_bytes    = 0; // bytes read from the file (whole aligned blocks)
        int64_t  t_read_us  = 0; // wall time of the read phases
        int64_t  t_total_us = 0; // wall time in read_rows() (waits for a read ahead included)

        uint64_t n_prefetch_calls = 0; // reads ahead that read something (prefetch_rows)
        uint64_t n_prefetch_rows  = 0; // rows read ahead into the cache (a lookup of one is a hit; a mispredicted row
                                       // is read ahead and never looked up)
        uint64_t n_prefetch_reads = 0;
        uint64_t n_prefetch_bytes = 0;
        int64_t  t_prefetch_us    = 0; // wall time of the reads ahead, on the stream's own thread
    };

    // the tensor's data is the n_rows x row_size bytes at offset in the file at path
    llama_tensor_stream(const std::string & name, const std::string & path, size_t offset, size_t row_size,
                        int64_t n_rows, const config & cfg);
    ~llama_tensor_stream(); // logs the summary

    llama_tensor_stream(const llama_tensor_stream &) = delete;
    llama_tensor_stream & operator=(const llama_tensor_stream &) = delete;

    // copy row rows[i] of the tensor to dst + i*row_size() for i < n; rows may repeat and come in any order
    // aborts if the file cannot be read: a model whose weights cannot be read cannot continue
    void read_rows(const int32_t * rows, size_t n, void * dst);

    // read rows into the cache ahead of their lookup, on the stream's own thread, and return at once: a prompt's next
    // ubatch's rows while the current one computes. A later read_rows() waits for a read ahead in progress and finds
    // its rows in the cache. Rows may repeat; one request waits at a time (a newer one replaces it). Nothing is read
    // without a cache, when the missing rows would not fit in it, or with LLAMA_LAZY_STREAM_PREFETCH=0. A failed read
    // ahead is logged once and dropped (the read on demand then reports the error). The bytes are the file's, as on
    // demand: outputs do not change.
    void prefetch_rows(const int32_t * rows, size_t n);

    // whether prefetch_rows() can read anything (a cache, reading ahead not switched off): callers skip predicting
    // rows otherwise
    bool prefetch_enabled();

    const std::string & name() const;
    size_t  row_size() const;
    int64_t n_rows() const;
    stats   get_stats() const;
    size_t  cache_rows() const;     // rows in the cache now
    size_t  cache_capacity() const; // rows the cache can hold
    bool    unbuffered() const;     // the file is read past the OS file cache

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// One graph's rows of a streamed tensor: a host tensor of the same type and row width, allocated when the graph is
// built (from the buffer type of the tensor's mapped placement, marked as weights) and filled by gather() when the
// graph's inputs are set. The graph gathers from tensor in place of the streamed tensor.
struct llama_stream_stage {
    ggml_tensor * tensor = nullptr; // [ne0 of the streamed tensor, capacity rows]

    // capacity: the most rows one gather() call will stage (the number of lookups of the graph)
    void init(const ggml_tensor * streamed, int64_t capacity, ggml_backend_buffer_type_t buft);

    // stage the distinct rows among rows[0..n) and rewrite rows[] to index the stage
    void gather(llama_tensor_stream & stream, int32_t * rows, size_t n);

private:
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;

    // scratch, reused across gather() calls
    std::vector<uint32_t> order;
    std::vector<int32_t>  uniq;
};

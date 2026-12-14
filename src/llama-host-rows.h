#pragma once

// Basalt's deferred PLE gather (https://github.com/jesdga95/basalt, v0.7.2, commit
// c696074aa19b348df8efcdf2ce5da31f3a61293e, MIT, (c) 2026 Jesús Gulfo; licence in licenses/LICENSE-basalt): in
// src/models/qwen4exp/decode/verify/batch_execution.cpp (run_slot_segs) a verify window's n-gram rows are gathered once
// its graph is launched; the graph runs the window's head meanwhile and waits for the hand-off before the PLE layer
// (record_inputs.cpp, ple_fork: wait_flag_ge, then copy_from_mapped).
//
// Here, for a host-resident table read through the mapping (llama.cpp's mmap): a worker thread reads and dequantizes
// a ubatch's rows while the scheduler launches the graph, and writes them to mapped memory that the graph's
// ggml_host_input_copy reads (see ggml.h). Glue: Basalt gathers on its decode thread after the launch; ggml's
// scheduler can hold that thread inside the launch (a later split that waits for the device), so the gather runs on
// its own thread, which also starts it before the launch.
//
// Written by an AI agent (Claude Opus 5.5) for the fork's owner.

#include "ggml.h"
#include "ggml-backend.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct llama_host_rows {
    // table: a host-resident [ne0, n_rows] tensor whose data is readable on the host (a mapping or a host buffer), of
    // a type the gather dequantizes as ggml's CPU get_rows does; dev: the device whose graphs take the rows; nullptr
    // and why on failure
    static std::unique_ptr<llama_host_rows> create(ggml_backend_dev_t dev, const ggml_tensor * table, int64_t max_rows,
            std::string & why);

    ~llama_host_rows();

    const ggml_host_input * desc() const { return &hi; }

    // rows a ubatch's input may gather
    int64_t max_rows() const { return n_max; }

    // the first caller (a context's scheduler) owns the rows: true for it, false for any other
    bool bind(const void * owner);

    // main thread, before the graph's launch (set_input): gather rows[0..n) in order for the graph's next run; need:
    // the rows whose pages are to be read first in one call (llama_prefetch_rows)
    void submit(const int32_t * rows, size_t n, std::vector<int32_t> need);

    // main thread, after a failed compute: the inputs the device did not take are withdrawn, so the next run takes
    // the next submit (waits for the worker and the device)
    void cancel(ggml_backend_sched_t sched);

    // LLAMA_PLE_DEFER_TMP=N: every N runs, the worker's time a run in parts
    void report();

private:
    llama_host_rows() = default;

    void run();
    void gather(const int32_t * rows, size_t n, const std::vector<int32_t> & need, float * out) const;

    struct job {
        uint32_t             n;    // the run's number
        std::vector<int32_t> rows;
        std::vector<int32_t> need;
    };

    const ggml_tensor * table = nullptr;
    int64_t             ne0   = 0;
    int64_t             n_max = 0;
    ggml_to_float_t     to_float = nullptr; // nullptr: F32 rows, copied

    ggml_host_input hi = {};

    ggml_backend_buffer_t buf_host = nullptr; // flag, abort, ack and the two slots, mapped
    ggml_backend_buffer_t buf_dev  = nullptr; // the device's count of runs
    ggml_context *        ctx_dev  = nullptr;

    uint32_t * flag  = nullptr;
    uint32_t * abort = nullptr;
    uint32_t * ack   = nullptr;
    float    * slots = nullptr;

    const void * owner = nullptr;

    uint32_t submitted = 0; // main thread: the last run's number

    std::mutex              m;
    std::condition_variable cv;      // a job, or stop
    std::condition_variable cv_idle; // the queue drained
    std::deque<job>         q;
    bool                    busy = false;
    bool                    stop = false;
    std::thread             worker;

    std::vector<float> buf; // the worker's rows before their slot is free

    // LLAMA_PLE_DEFER_TMP
    int    tmp_every = 0;
    int    tmp_n     = 0;
    double tmp_read_ms = 0, tmp_rows_ms = 0, tmp_wait_ms = 0, tmp_write_ms = 0, tmp_need = 0;
    double tmp_dev_ms = 0; // the device's waits for the hand-off (ack[1]) of the runs done when the next job starts
    int    tmp_dev_n  = 0;
};

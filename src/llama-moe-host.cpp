// The host half of the hosted MoE, see llama-moe-host.h. The thread follows Basalt's session_run_token
// (src/models/qwen4exp/decode/session.cpp) and builds the pool's jobs as Basalt's expert_pool_dispatch_multi does
// (src/models/qwen4exp/decode/expert_dispatch.cpp); Basalt v0.7.2, MIT, (c) 2026 Jesús Gulfo, licence in
// licenses/LICENSE-basalt. Written new for the fork by an AI agent (Claude Opus 5.5).

#include "llama-moe-host.h"

#include "llama-impl.h"

#ifdef LLAMA_BASALT_CPU_POOL

#include "ggml-cpp.h"

#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#define LLAMA_MOE_HOST_PAUSE() _mm_pause()
#else
#define LLAMA_MOE_HOST_PAUSE() std::this_thread::yield()
#endif

namespace bkc = basalt::kernels::cpu;

namespace {

// the expert layout of a hosted layer
struct host_layer {
    bool ok = false;
    bool blob = false; // a Basalt pack: gate, up, down and the scale tail of an expert in one blob, one fmt for the layer
    bkc::NativeFmt fmt;
    const uint8_t * gate = nullptr;
    const uint8_t * up   = nullptr;
    const uint8_t * down = nullptr;
    size_t nb_gate = 0;
    size_t nb_up   = 0;
    size_t nb_down = 0;
};

class moe_host_impl final : public llama_moe_host {
public:
    moe_host_impl(ggml_backend_t backend, int32_t n_layer, int32_t n_expert, int32_t n_used, int64_t n_embd) :
            backend(backend), n_layer(n_layer), n_expert(n_expert), n_used(n_used), n_embd(n_embd),
            layers(n_layer), host_count(n_layer, 0), res_host((size_t) n_layer*n_expert, -1) {}

    ~moe_host_impl() override {
        {
            std::lock_guard<std::mutex> lock(mu);
            stop = true;
        }
        if (mh.abort != nullptr) {
            store_word(mh.abort, 1); // a device wait still pending returns
        }
        cv.notify_all();
        if (thread.joinable()) {
            thread.join();
        }
        // a graph still running reads the mailbox
        ggml_backend_synchronize(backend);
        if (act != nullptr) {
            basalt::platform::free_aligned(act);
        }
    }

    bool init(ggml_backend_buffer_type_t buft, const std::vector<llama_moe_host_layer> & src, std::string & why) {
        int32_t n_ok = 0;
        for (int32_t il = 0; il < n_layer; ++il) {
            if (src[il].gate == nullptr) {
                continue;
            }
            std::string err;
            if (setup_layer(src[il], layers[il], err)) {
                n_ok++;
            } else if (n_reasons++ < 3) {
                LLAMA_LOG_INFO("%s: layer %d is not hosted: %s\n", __func__, il, err.c_str());
            }
        }
        if (n_ok == 0) {
            why = "no layer has an expert format the CPU expert pool computes";
            return false;
        }

        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (host_buft == nullptr) {
            why = "the device has no mapped host memory";
            return false;
        }

        // the mailbox, in mapped host memory
        auto pad = [](size_t n) { return (n + 63) & ~(size_t) 63; };
        const size_t sz_words = pad((size_t) n_layer*sizeof(uint32_t));
        const size_t sz_info  = pad((size_t) n_layer*4*sizeof(int32_t));
        const size_t sz_ids   = pad((size_t) n_layer*max_tokens*n_used*sizeof(int32_t));
        const size_t sz_x     = pad((size_t) n_layer*max_tokens*n_embd*sizeof(float));
        const size_t sz_y     = pad((size_t) max_tokens*n_used*n_embd*sizeof(float));
        const size_t size     = 2*sz_words + 64 + sz_info + sz_ids + sz_x + sz_y;
        buf_host.reset(ggml_backend_buft_alloc_buffer(host_buft, size));
        if (!buf_host || ggml_backend_buffer_get_type(buf_host.get()) != host_buft) {
            why = "the mapped host memory could not be allocated";
            return false;
        }
        uint8_t * p = (uint8_t *) ggml_backend_buffer_get_base(buf_host.get());
        std::memset(p, 0, size);
        mh.seq   = (uint32_t *) p; p += sz_words;
        mh.flag  = (uint32_t *) p; p += sz_words;
        mh.abort = (uint32_t *) p; p += 64;
        mh.info  = (int32_t  *) p; p += sz_info;
        mh.ids   = (int32_t  *) p; p += sz_ids;
        mh.x     = (float    *) p; p += sz_x;
        mh.y     = (float    *) p;
        mh.n_embd   = n_embd;
        mh.n_used   = n_used;
        mh.n_tokens = max_tokens;

        // the residency table and the publish counts, on the device
        ggml_init_params params = {
            /*.mem_size   =*/ 2*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_dev.reset(ggml_init(params));
        t_res   = ggml_new_tensor_2d(ctx_dev.get(), GGML_TYPE_I32, n_expert, n_layer);
        t_count = ggml_new_tensor_2d(ctx_dev.get(), GGML_TYPE_I32, n_layer, 2);
        ggml_set_name(t_res,   "moe_host.res");
        ggml_set_name(t_count, "moe_host.count");
        buf_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev.get(), buft));
        if (!buf_dev) {
            why = "the device tables could not be allocated";
            return false;
        }
        ggml_backend_buffer_clear(buf_dev.get(), 0);
        ggml_backend_tensor_set(t_res, res_host.data(), 0, ggml_nbytes(t_res));
        // as weights, the ops that read them run on the device
        ggml_backend_buffer_set_usage(buf_dev.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        mh.count = (uint32_t *) t_count->data;
        mh.miss  = (uint32_t *) t_count->data + n_layer;

        act_stride = bkc::kNativeActBytes;
        for (const host_layer & l : layers) {
            if (l.ok) {
                act_stride = std::max(act_stride, l.fmt.act_bytes);
            }
        }
        act_stride = (act_stride + 63)/64*64;
        act = (uint8_t *) basalt::platform::alloc_aligned(act_stride*max_tokens, 64);

        // Basalt's startup (program/cli/startup.cpp): the CPU expert pool keeps its speed while the window is in the
        // background; Windows otherwise lowers the process's quality of service and a hybrid CPU keeps the workers on
        // its efficiency cores. Off unless LLAMA_MOE_HOST_FULL_SPEED=1: on the card (round K3, ledger row D3) it changed
        // nothing (ABBA 13.65 and 13.77 ms a step on, 13.55 and 13.21 off), and Basalt's own serve mode does not call it.
        static const bool full_speed = [] {
            const char * e = getenv("LLAMA_MOE_HOST_FULL_SPEED");
            return e != nullptr && atoi(e) != 0;
        }();
        if (full_speed && !basalt::platform::keep_full_speed()) {
            LLAMA_LOG_WARN("%s: hosted MoE: full-speed scheduling refused: decode slows while the window is in the "
                "background\n", __func__);
        }

        const bkc::PoolAffinity affinity = bkc::PoolAffinity::All;
        pool = std::make_unique<bkc::ExpertPool>(bkc::start_pool_workers(0, false, affinity), affinity);

        thread = std::thread([this] { serve_loop(); });

        LLAMA_LOG_INFO("%s: hosted MoE: %d of %d layers, %d CPU pool workers, %.2f MiB of mapped host memory\n", __func__,
            n_ok, n_layer, pool->workers(), size/1024.0/1024.0);
        return true;
    }

    bool layer_ok(int32_t il) const override {
        return il >= 0 && il < n_layer && layers[il].ok;
    }

    int32_t n_used_max() const override {
        return n_used;
    }

    const ggml_moe_host * desc() const override {
        return &mh;
    }

    ggml_tensor * res() const override {
        return t_res;
    }

    bool wait_idle(std::vector<llama_moe_host_served> & served) override {
        served.clear();
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return gen_done == gen_armed; });
        if (failed) {
            lock.unlock();
            reset();
            return false;
        }
        served.swap(served_last);
        return true;
    }

    void cancel() override {
        {
            std::lock_guard<std::mutex> lock(mu);
            if (gen_done == gen_armed) {
                return;
            }
        }
        // the thread gives up on the armed graph at its next check, and wait_idle resets the protocol
        cancelled.store(true, std::memory_order_relaxed);
        std::vector<llama_moe_host_served> unused;
        wait_idle(unused);
        cancelled.store(false, std::memory_order_relaxed);
    }

    bool idle() override {
        std::lock_guard<std::mutex> lock(mu);
        return gen_done == gen_armed;
    }

    void set_residency(const std::vector<int32_t> & res, int32_t l0, int32_t l1) override {
        GGML_ASSERT(res.size() == res_host.size());
        GGML_ASSERT(0 <= l0 && l0 < l1 && l1 <= n_layer);
        // the buffer stays and the copy below reads it; a pageable source is staged by the call, so the next
        // assignment cannot change an upload still in flight (a page-locked res_host would need an event)
        const size_t i0 = (size_t) l0*n_expert;
        const size_t n  = (size_t) (l1 - l0)*n_expert;
        std::copy(res.begin() + i0, res.begin() + i0 + n, res_host.begin() + i0);
        ggml_backend_tensor_set_async(backend, t_res, res_host.data() + i0, i0*sizeof(int32_t), n*sizeof(int32_t));
    }

    void arm(const std::vector<int32_t> & list) override {
        if (list.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            armed = list;
            gen_armed++;
        }
        cv.notify_all();
    }

    void log_stats() const override {
        if (st_publish == 0) {
            return;
        }
        LLAMA_LOG_INFO("%s: hosted MoE: %llu graphs, %llu layer publishes, %llu with misses (%.1f%%), %llu miss rows, "
            "%.3f ms of pool time per graph, %llu failures\n", __func__,
            (unsigned long long) st_graphs, (unsigned long long) st_publish, (unsigned long long) st_publish_miss,
            100.0*st_publish_miss/st_publish, (unsigned long long) st_rows, st_graphs ? st_pool_ms/st_graphs : 0.0,
            (unsigned long long) st_failures);
    }

    std::string stats_str() const override {
        char buf[320];
        snprintf(buf, sizeof(buf), "host: %llu graphs, %llu layer publishes, %llu with misses (%.1f a graph), "
            "%llu of %llu rows on the CPU (%.2f%%, %.2f a graph), pool %.3f ms a graph",
            (unsigned long long) st_graphs, (unsigned long long) st_publish, (unsigned long long) st_publish_miss,
            st_graphs ? (double) st_publish_miss/st_graphs : 0.0, (unsigned long long) st_rows,
            (unsigned long long) st_rows_all, st_rows_all ? 100.0*st_rows/st_rows_all : 0.0,
            st_graphs ? (double) st_rows/st_graphs : 0.0, st_graphs ? st_pool_ms/st_graphs : 0.0);
        return buf;
    }

private:
    static void store_word(uint32_t * w, uint32_t v) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile uint32_t *) w = v;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    static uint32_t load_word(const uint32_t * w) {
        return *(const volatile uint32_t *) w;
    }

    bool setup_layer(const llama_moe_host_layer & s, host_layer & l, std::string & err) {
        const ggml_tensor * gate = s.gate;
        const ggml_tensor * down = s.down;
        const bool merged = s.up == nullptr;
        const int64_t n_ff = merged ? gate->ne[1]/2 : gate->ne[1];
        const ggml_tensor * up = merged ? gate : s.up;
        if (gate->ne[0] != n_embd || down->ne[0] != n_ff || down->ne[1] != n_embd || up->ne[0] != n_embd ||
                gate->ne[2] != n_expert || up->ne[2] != n_expert || down->ne[2] != n_expert) {
            err = "unexpected expert shapes";
            return false;
        }
        // the pool takes ggml type ids from its own copy of ggml (src/basalt/include/basalt/ggml/ggml.h): only the types
        // whose ids the two agree on reach it (the fork's other ids mean nothing there, or another type)
        for (const ggml_tensor * t : { gate, up, down }) {
            switch (t->type) {
                case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ1_S:
                case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ1_M:
                case GGML_TYPE_MXFP4: case GGML_TYPE_NVFP4:
                    break;
                default:
                    err = std::string("the CPU expert pool has no ") + ggml_type_name(t->type) + " rows";
                    return false;
            }
        }
        if (!bkc::native_fmt(gate->type, down->type, n_embd, n_ff, l.fmt, err, 0.0f, up->type)) {
            return false;
        }
        l.gate    = (const uint8_t *) gate->data;
        l.up      = (const uint8_t *) up->data + (merged ? n_ff*gate->nb[1] : 0);
        l.down    = (const uint8_t *) down->data;
        l.nb_gate = gate->nb[2];
        l.nb_up   = up->nb[2];
        l.nb_down = down->nb[2];
        for (const ggml_tensor * t : { gate, up, down }) {
            if (t->nb[1] != ggml_row_size(t->type, t->ne[0])) {
                err = "expert rows are not contiguous";
                return false;
            }
        }
        l.blob = l.nb_gate == l.fmt.bytes && l.nb_up == l.fmt.bytes && l.nb_down == l.fmt.bytes &&
            l.up == l.gate + l.fmt.up_off && l.down == l.gate + l.fmt.down_off;
        if (l.fmt.tail != 0 && !l.blob) {
            err = "NVFP4 experts are computed from a Basalt pack's blobs only (their scales are in the blob's tail)";
            return false;
        }
        if (s.scaled && l.fmt.tail == 0) {
            err = "experts with weight scales";
            return false;
        }
        l.ok = true;
        return true;
    }

    // after a failure: the device and the host start counting again from zero
    void reset() {
        ggml_backend_synchronize(backend);
        std::vector<uint32_t> zeros((size_t) 2*n_layer, 0);
        ggml_backend_tensor_set(t_count, zeros.data(), 0, ggml_nbytes(t_count));
        std::fill(host_count.begin(), host_count.end(), 0);
        for (int32_t il = 0; il < n_layer; ++il) {
            store_word(mh.seq + il, 0);
            store_word(mh.flag + il, 0);
        }
        store_word(mh.abort, 0);
        std::lock_guard<std::mutex> lock(mu);
        failed = false;
        served_last.clear();
    }

    void serve_loop() {
        using clock = std::chrono::steady_clock;
        std::vector<int32_t> list;
        std::vector<llama_moe_host_served> served;
        uint64_t gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock, [&] { return stop || gen_armed != gen_done; });
                if (stop) {
                    return;
                }
                list = armed;
                gen  = gen_armed;
            }
            served.clear();
            bool ok = true;
            double pool_ms = 0.0;
            for (const int32_t il : list) {
                const uint32_t want = host_count[il] + 1;
                const auto t0 = clock::now();
                uint32_t spins = 0;
                // equality on purpose: a layer published twice before the host read it (build_lookup publishes a layer
                // once per graph) would hold only the second publish, so it ends in the timeout and the abort, not served
                while (load_word(mh.seq + il) != want) {
                    LLAMA_MOE_HOST_PAUSE();
                    if ((++spins & 1023u) == 0) {
                        if (stop) {
                            return;
                        }
                        if (cancelled.load(std::memory_order_relaxed)) {
                            ok = false; // the graph failed before the device published this layer
                            break;
                        }
                        if (clock::now() - t0 > std::chrono::seconds(20)) {
                            LLAMA_LOG_ERROR("%s: hosted MoE: layer %d was not published in 20 s (expected %u, seen %u)\n",
                                __func__, il, want, load_word(mh.seq + il));
                            ok = false;
                            break;
                        }
                    }
                }
                if (!ok) {
                    break;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                host_count[il] = want;

                const int32_t * info = mh.info + 4*(size_t) il;
                const int64_t nt = info[0];
                const int32_t nm = info[1];
                const int32_t nu = info[2];
                const int32_t * ids = mh.ids + (size_t) il*max_tokens*n_used;
                auto & sv = served.emplace_back();
                sv.il = il;
                sv.n_tokens = nt;
                sv.n_used = nu;
                sv.ids.assign(ids, ids + nt*nu);
                st_publish++;
                st_rows_all += (uint64_t) (nt*nu);
                if (nm > 0) {
                    const auto t1 = clock::now();
                    serve_layer(il, nt, nu);
                    pool_ms += std::chrono::duration<double, std::milli>(clock::now() - t1).count();
                    st_publish_miss++;
                    store_word(mh.flag + il, want);
                }
            }
            if (!ok) {
                // the device's waits return on the abort and its gathers read the host's rows: NaN rows make the
                // outputs of this graph visibly invalid instead of plausible values from an earlier graph
                std::fill(mh.y, mh.y + (size_t) max_tokens*n_used*n_embd, std::numeric_limits<float>::quiet_NaN());
                store_word(mh.abort, 1);
                st_failures++;
            }
            st_graphs++;
            st_pool_ms += pool_ms;
            {
                std::lock_guard<std::mutex> lock(mu);
                served_last.swap(served);
                failed   = !ok;
                gen_done = gen;
            }
            cv.notify_all();
        }
    }

    // the misses of layer il: as Basalt's expert_pool_dispatch_multi, one job per expert with the tokens that use it
    void serve_layer(int32_t il, int64_t nt, int32_t nu) {
        const host_layer & l = layers[il];
        const int32_t * ids = mh.ids + (size_t) il*max_tokens*n_used;
        const float   * x   = mh.x + (size_t) il*max_tokens*n_embd;
        const int32_t * res = res_host.data() + (size_t) il*n_expert;
        auto miss = [&](int32_t e) { return e < 0 || e >= n_expert || res[e] < 0; };

        for (int64_t t = 0; t < nt; ++t) {
            bool need = false;
            for (int32_t j = 0; j < nu; ++j) {
                need = need || miss(ids[t*nu + j]);
            }
            if (need) {
                bkc::native_quant_act(l.fmt, x + t*n_embd, act + t*act_stride);
            }
        }

        int n_jobs = 0;
        std::fill(job_of.begin(), job_of.end(), (int16_t) -1);
        for (int64_t t = 0; t < nt; ++t) {
            for (int32_t j = 0; j < nu; ++j) {
                const int64_t i = t*nu + j;
                const int32_t e = ids[i];
                if (!miss(e)) {
                    continue;
                }
                float * row = mh.y + i*n_embd;
                if (e < 0 || e >= n_expert) {
                    std::memset(row, 0, n_embd*sizeof(float));
                    continue;
                }
                int16_t & jo = job_of[e];
                if (jo >= 0 && jobs[jo].nt == bkc::MAXT) {
                    jo = -1;
                }
                if (jo < 0) {
                    jo = (int16_t) n_jobs++;
                    bkc::ExpertJobMulti & nj = jobs[jo];
                    nj = bkc::ExpertJobMulti{};
                    nj.blob = l.gate + (size_t) e*l.nb_gate;
                    if (!l.blob) {
                        // separate tensors: the offsets of up and down from the gate of this expert, modulo 2^64
                        bkc::NativeFmt & f = fmts[jo];
                        f = l.fmt;
                        f.up_off   = (size_t) ((uintptr_t) (l.up   + (size_t) e*l.nb_up)   - (uintptr_t) nj.blob);
                        f.down_off = (size_t) ((uintptr_t) (l.down + (size_t) e*l.nb_down) - (uintptr_t) nj.blob);
                        nj.fmt = &f;
                    }
                }
                bkc::ExpertJobMulti & jb = jobs[jo];
                jb.nact[jb.nt] = act + t*act_stride;
                jb.out[jb.nt]  = row;
                jb.nt++;
                st_rows++;
            }
        }
        for (int j0 = 0; j0 < n_jobs; j0 += bkc::ExpertPool::kMaxSplitMulti) {
            pool->run_split_multi_native(l.fmt, jobs.data() + j0, std::min(bkc::ExpertPool::kMaxSplitMulti, n_jobs - j0));
        }
    }

    ggml_backend_t backend;
    const int32_t n_layer;
    const int32_t n_expert;
    const int32_t n_used;
    const int64_t n_embd;
    int32_t n_reasons = 0;

    std::vector<host_layer> layers;
    std::vector<uint32_t> host_count;
    std::vector<int32_t> res_host;

    ggml_moe_host mh = {};
    ggml_backend_buffer_ptr buf_host;
    ggml_context_ptr ctx_dev;
    ggml_backend_buffer_ptr buf_dev;
    ggml_tensor * t_res   = nullptr;
    ggml_tensor * t_count = nullptr;

    std::unique_ptr<bkc::ExpertPool> pool;
    uint8_t * act = nullptr;
    size_t act_stride = 0;
    std::vector<int16_t> job_of = std::vector<int16_t>(n_expert, -1);
    std::vector<bkc::ExpertJobMulti> jobs = std::vector<bkc::ExpertJobMulti>(max_tokens*n_used);
    std::vector<bkc::NativeFmt> fmts = std::vector<bkc::NativeFmt>(max_tokens*n_used);

    std::thread thread;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> stop{false};      // read in the spin loop without the mutex
    std::atomic<bool> cancelled{false}; // the armed graph failed to compute (cancel)
    bool failed = false;
    uint64_t gen_armed = 0;
    uint64_t gen_done  = 0;
    std::vector<int32_t> armed;
    std::vector<llama_moe_host_served> served_last;

    // read by log_stats after the graphs
    uint64_t st_graphs = 0;
    uint64_t st_publish = 0;
    uint64_t st_publish_miss = 0;
    uint64_t st_rows = 0;
    uint64_t st_rows_all = 0; // the published rows, served on the device or the CPU
    uint64_t st_failures = 0;
    double   st_pool_ms = 0.0;
};

} // namespace

std::unique_ptr<llama_moe_host> llama_moe_host::create(ggml_backend_t backend, ggml_backend_buffer_type_t buft,
        const std::vector<llama_moe_host_layer> & layers, int32_t n_expert, int32_t n_used) {
    if (!bkc::cpu_kernels_ok()) {
        LLAMA_LOG_WARN("%s: hosted MoE disabled: the CPU expert pool needs AVX2\n", __func__);
        return nullptr;
    }
    int64_t n_embd = 0;
    for (const auto & l : layers) {
        if (l.gate != nullptr) {
            n_embd = l.gate->ne[0];
            break;
        }
    }
    if (n_embd == 0 || n_used <= 0 || n_expert <= 0) {
        return nullptr;
    }
    auto res = std::make_unique<moe_host_impl>(backend, (int32_t) layers.size(), n_expert, n_used, n_embd);
    std::string why;
    if (!res->init(buft, layers, why)) {
        LLAMA_LOG_WARN("%s: hosted MoE disabled: %s\n", __func__, why.c_str());
        return nullptr;
    }
    return res;
}

#else // LLAMA_BASALT_CPU_POOL

std::unique_ptr<llama_moe_host> llama_moe_host::create(ggml_backend_t, ggml_backend_buffer_type_t,
        const std::vector<llama_moe_host_layer> &, int32_t, int32_t) {
    LLAMA_LOG_WARN("%s: hosted MoE disabled: this build has no CPU expert pool (x86-64 only)\n", __func__);
    return nullptr;
}

#endif // LLAMA_BASALT_CPU_POOL

// Basalt's deferred PLE gather on a worker thread: see llama-host-rows.h.
// Written by an AI agent (Claude Opus 5.5) for the fork's owner.

#include "llama-host-rows.h"

#include "llama-impl.h"

#include "ggml-alloc.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

uint32_t load_word(const uint32_t * w) {
    const uint32_t v = *(const volatile uint32_t *) w;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
}

void store_word(uint32_t * w, uint32_t v) {
    // the rows written before it are seen by the device before the word (Basalt's ar_handoff)
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *(volatile uint32_t *) w = v;
}

// a >= b for run numbers that wrap
bool at_least(uint32_t a, uint32_t b) {
    return (int32_t) (a - b) >= 0;
}

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

} // namespace

std::unique_ptr<llama_host_rows> llama_host_rows::create(ggml_backend_dev_t dev, const ggml_tensor * table,
        int64_t max_rows, std::string & why) {
    if (dev == nullptr || table == nullptr || max_rows <= 0) {
        why = "no device or table";
        return nullptr;
    }
    if (table->data == nullptr || table->buffer == nullptr || !ggml_backend_buffer_is_host(table->buffer)) {
        why = "the table is not in host memory";
        return nullptr;
    }
    if (table->ne[2] != 1 || table->ne[3] != 1) {
        why = "the table is not two-dimensional";
        return nullptr;
    }
    ggml_to_float_t to_float = nullptr;
    if (table->type != GGML_TYPE_F32) {
        // ggml's CPU get_rows dequantizes a quantized row with the type's to_float; F16 and BF16 convert exactly
        // either way
        to_float = ggml_get_type_traits(table->type)->to_float;
        if (to_float == nullptr || table->ne[0] % ggml_blck_size(table->type) != 0) {
            why = std::string("no row conversion for ") + ggml_type_name(table->type);
            return nullptr;
        }
    }
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (host_buft == nullptr) {
        why = "the device has no mapped host memory";
        return nullptr;
    }

    std::unique_ptr<llama_host_rows> r(new llama_host_rows());
    r->table    = table;
    r->ne0      = table->ne[0];
    r->n_max    = max_rows;
    r->to_float = to_float;

    const int64_t slot = (max_rows*r->ne0 + 63)/64*64;
    const size_t  size = 256 + 2*(size_t) slot*sizeof(float);
    r->buf_host = ggml_backend_buft_alloc_buffer(host_buft, size);
    if (r->buf_host == nullptr || ggml_backend_buffer_get_type(r->buf_host) != host_buft) {
        why = "the mapped host memory could not be allocated";
        return nullptr;
    }
    uint8_t * p = (uint8_t *) ggml_backend_buffer_get_base(r->buf_host);
    std::memset(p, 0, size);
    r->flag  = (uint32_t *) (p +   0);
    r->abort = (uint32_t *) (p +  64);
    r->ack   = (uint32_t *) (p + 128);
    r->slots = (float    *) (p + 256);

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    r->ctx_dev = ggml_init(params);
    ggml_tensor * count = ggml_new_tensor_1d(r->ctx_dev, GGML_TYPE_I32, 16);
    ggml_set_name(count, "host_rows.count");
    r->buf_dev = ggml_backend_alloc_ctx_tensors_from_buft(r->ctx_dev, ggml_backend_dev_buffer_type(dev));
    if (r->buf_dev == nullptr) {
        why = "the device's count could not be allocated";
        return nullptr;
    }
    ggml_backend_buffer_clear(r->buf_dev, 0);

    r->hi.src   = r->slots;
    r->hi.flag  = r->flag;
    r->hi.abort = r->abort;
    r->hi.ack   = r->ack;
    r->hi.count = (uint32_t *) count->data;
    r->hi.slot  = slot;

    r->buf.resize((size_t) slot);

    if (const char * e = getenv("LLAMA_PLE_DEFER_TMP")) {
        r->tmp_every = atoi(e);
    }

    r->worker = std::thread([p = r.get()] { p->run(); });

    return r;
}

llama_host_rows::~llama_host_rows() {
    if (worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
        }
        cv.notify_all();
        if (abort != nullptr) {
            store_word(abort, 1); // a device still waiting goes on (its input is then undefined)
        }
        worker.join();
    }
    if (buf_dev != nullptr) {
        ggml_backend_buffer_free(buf_dev);
    }
    if (ctx_dev != nullptr) {
        ggml_free(ctx_dev);
    }
    if (buf_host != nullptr) {
        ggml_backend_buffer_free(buf_host);
    }
}

bool llama_host_rows::bind(const void * who) {
    std::lock_guard<std::mutex> lk(m);
    if (owner == nullptr) {
        owner = who;
    }
    return owner == who;
}

void llama_host_rows::submit(const int32_t * rows, size_t n, std::vector<int32_t> need) {
    GGML_ASSERT((int64_t) n <= n_max);
    job j;
    j.n = ++submitted;
    j.rows.assign(rows, rows + n);
    j.need = std::move(need);
    {
        std::lock_guard<std::mutex> lk(m);
        q.push_back(std::move(j));
    }
    cv.notify_one();
}

void llama_host_rows::cancel(ggml_backend_sched_t sched) {
    {
        std::unique_lock<std::mutex> lk(m);
        cv_idle.wait(lk, [this] { return q.empty() && !busy; });
    }
    // every run that was launched has its input now, so the device finishes; what it did not take is withdrawn
    ggml_backend_sched_synchronize(sched);
    const uint32_t a = load_word(ack);
    if (load_word(flag) != a) {
        LLAMA_LOG_WARN("%s: %u deferred PLE input(s) withdrawn after a failed compute\n", __func__,
                (unsigned) (load_word(flag) - a));
        store_word(flag, a);
    }
    submitted = a;
}

void llama_host_rows::gather(const int32_t * rows, size_t n, const std::vector<int32_t> & need, float * out) const {
    const auto t0 = std::chrono::steady_clock::now();
    if (!need.empty()) {
        // one call for the cold rows, so their reads run together (sixteen serial page faults cost milliseconds)
        llama_prefetch_rows(table, need.data(), need.size());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const char * base = (const char *) table->data;
    const size_t nb1  = table->nb[1];
    for (size_t i = 0; i < n; ++i) {
        const int32_t r = rows[i];
        GGML_ASSERT(r >= 0 && r < table->ne[1]);
        const char * src = base + (size_t) r*nb1;
        if (to_float != nullptr) {
            to_float(src, out + i*ne0, ne0);
        } else {
            std::memcpy(out + i*ne0, src, (size_t) ne0*sizeof(float));
        }
    }
    if (tmp_every > 0) {
        auto * self = const_cast<llama_host_rows *>(this);
        self->tmp_read_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        self->tmp_rows_ms += ms_since(t1);
        self->tmp_need    += (double) need.size();
    }
}

void llama_host_rows::run() {
    for (;;) {
        job j;
        {
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, [this] { return stop || !q.empty(); });
            if (stop) {
                return;
            }
            j = std::move(q.front());
            q.pop_front();
            busy = true;
        }

        // slot n % 2 was last read by run n - 2
        float * slot = slots + (size_t) (j.n & 1)*hi.slot;
        const uint32_t prev = j.n - 2;
        const uint32_t a = load_word(ack);
        const bool free_now = at_least(a, prev);
        if (tmp_every > 0 && a == j.n - 1 && j.n > 1) {
            tmp_dev_ms += load_word(ack + 1)/1e6;
            tmp_dev_n++;
        }
        gather(j.rows.data(), j.rows.size(), j.need, free_now ? slot : buf.data());

        const auto tw = std::chrono::steady_clock::now();
        bool stopped = false;
        if (!free_now) {
            for (uint32_t spins = 0; !at_least(load_word(ack), prev); ++spins) {
                if ((spins & 255) == 255) {
                    std::lock_guard<std::mutex> lk(m);
                    if (stop) {
                        stopped = true;
                        break;
                    }
                }
                std::this_thread::yield();
            }
            if (!stopped) {
                std::memcpy(slot, buf.data(), j.rows.size()*(size_t) ne0*sizeof(float));
            }
        }
        if (tmp_every > 0) {
            tmp_wait_ms += ms_since(tw);
        }
        if (!stopped) {
            const auto tf = std::chrono::steady_clock::now();
            store_word(flag, j.n);
            if (tmp_every > 0) {
                tmp_write_ms += ms_since(tf);
                if (++tmp_n == tmp_every) {
                    report();
                }
            }
        }

        {
            std::lock_guard<std::mutex> lk(m);
            busy = false;
            if (q.empty()) {
                cv_idle.notify_all();
            }
            if (stopped) {
                return;
            }
        }
    }
}

void llama_host_rows::report() {
    if (tmp_n == 0) {
        return;
    }
    const double n = (double) tmp_n;
    fprintf(stderr, "PLE_DEFER_TMP %d runs (ms a run): read %.3f, rows %.3f, slot wait %.3f, hand-off %.3f; "
            "%.1f rows read first a run; the device waited %.3f ms a run (%d runs seen)\n", tmp_n, tmp_read_ms/n,
            tmp_rows_ms/n, tmp_wait_ms/n, tmp_write_ms/n, tmp_need/n, tmp_dev_n > 0 ? tmp_dev_ms/tmp_dev_n : 0.0,
            tmp_dev_n);
    tmp_n = 0;
    tmp_read_ms = tmp_rows_ms = tmp_wait_ms = tmp_write_ms = tmp_need = 0;
    tmp_dev_ms = 0;
    tmp_dev_n  = 0;
}

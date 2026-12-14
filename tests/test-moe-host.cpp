// test-moe-host: the GGML_OP_MOE_HOST protocol (ggml_moe_host_publish, ggml_moe_host_gather) on a GPU backend, with a
// host thread in the role of the hosted MoE's server (src/llama-moe-host.cpp), and the prefill streaming modes
// (ggml_moe_host_stream_wait, ggml_moe_host_stream_done). Exits 0 without a device that supports the op, as on
// machines without a GPU. Written by an AI agent (Claude Opus 5.5) for the fork's owner.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace {

constexpr int n_embd   = 64;
constexpr int n_used   = 4;
constexpr int n_tokens = 3;
constexpr int n_expert = 16;
constexpr int n_layer  = 2;
constexpr int il       = 1;

int n_fail = 0;

void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        n_fail++;
    }
}

uint32_t load_word(const uint32_t * w) {
    return *(const volatile uint32_t *) w;
}

void store_word(uint32_t * w, uint32_t v) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *(volatile uint32_t *) w = v;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// what the host computes for expert e of token t, and what the device's cached experts gave for selected expert i
float host_value(int e, int t, int c) { return 0.5f*(t*n_embd + c) + 100.0f*e; }
float hit_value(int i, int c)         { return 10000.0f + 10.0f*i + 0.001f*c; }

// even experts are in the cache, at slot e/2; a miss reads k_miss_slot (not 0: the elastic KV may own slot 0)
int32_t slot_of(int e) { return e % 2 == 0 ? e/2 : -1; }
constexpr int32_t k_miss_slot = 7;

struct fixture {
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_ptr buf_host;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    ggml_moe_host mh = {};
    ggml_tensor * x = nullptr;
    ggml_tensor * ids_all = nullptr; // [n_expert, n_tokens]: the selected experts are a strided view of it, as after top-k
    ggml_tensor * res = nullptr;
    ggml_tensor * hits = nullptr;
    ggml_tensor * count = nullptr;
    ggml_tensor * pub = nullptr;
    ggml_tensor * out = nullptr;
    ggml_cgraph * gf = nullptr;
};

bool setup(fixture & f, ggml_backend_dev_t dev) {
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (host_buft == nullptr) {
        return false;
    }
    f.backend = ggml_backend_dev_init(dev, nullptr);
    if (f.backend == nullptr) {
        return false;
    }

    // the mailbox, in mapped host memory
    const size_t sz_ids = (size_t) n_layer*n_tokens*n_used*sizeof(int32_t);
    const size_t sz_x   = (size_t) n_layer*n_tokens*n_embd*sizeof(float);
    const size_t sz_y   = (size_t) n_tokens*n_used*n_embd*sizeof(float);
    const size_t size   = 3*64 + n_layer*64 + sz_ids + sz_x + sz_y + 64;
    f.buf_host.reset(ggml_backend_buft_alloc_buffer(host_buft, size));
    if (!f.buf_host || ggml_backend_buffer_get_type(f.buf_host.get()) != host_buft) {
        return false;
    }
    uint8_t * p = (uint8_t *) ggml_backend_buffer_get_base(f.buf_host.get());
    memset(p, 0, size);
    f.mh.seq   = (uint32_t *) p; p += 64;
    f.mh.flag  = (uint32_t *) p; p += 64;
    f.mh.abort = (uint32_t *) p; p += 64;
    f.mh.info  = (int32_t  *) p; p += n_layer*64;
    f.mh.ids   = (int32_t  *) p; p += sz_ids;
    f.mh.x     = (float    *) p; p += sz_x;
    f.mh.y     = (float    *) (((uintptr_t) p + 15) & ~(uintptr_t) 15);
    f.mh.n_embd   = n_embd;
    f.mh.n_used   = n_used;
    f.mh.n_tokens = n_tokens;

    ggml_init_params params = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    f.ctx.reset(ggml_init(params));
    ggml_context * ctx = f.ctx.get();
    f.x       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    f.ids_all = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_tokens);
    f.res     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_expert);
    f.hits    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_used, n_tokens);
    f.count   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_layer, 2);
    ggml_tensor * ids = ggml_view_2d(ctx, f.ids_all, n_used, n_tokens, f.ids_all->nb[1], 0);
    f.pub = ggml_moe_host_publish(ctx, f.x, ids, f.res, &f.mh, il, k_miss_slot);
    f.out = ggml_moe_host_gather(ctx, f.pub, f.hits, &f.mh, il);
    if (!ggml_backend_supports_op(f.backend, f.pub) || !ggml_backend_supports_op(f.backend, f.out)) {
        return false;
    }
    f.gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(f.gf, f.out);
    f.buf.reset(ggml_backend_alloc_ctx_tensors(ctx, f.backend));
    if (!f.buf) {
        return false;
    }
    ggml_backend_buffer_clear(f.buf.get(), 0);
    f.mh.count = (uint32_t *) f.count->data;
    f.mh.miss  = (uint32_t *) f.count->data + n_layer;

    std::vector<float> xv(n_embd*n_tokens);
    for (size_t i = 0; i < xv.size(); ++i) {
        xv[i] = (float) i;
    }
    ggml_backend_tensor_set(f.x, xv.data(), 0, ggml_nbytes(f.x));
    std::vector<int32_t> rv(n_expert);
    for (int e = 0; e < n_expert; ++e) {
        rv[e] = slot_of(e);
    }
    ggml_backend_tensor_set(f.res, rv.data(), 0, ggml_nbytes(f.res));
    std::vector<float> hv(n_embd*n_used*n_tokens);
    for (int i = 0; i < n_used*n_tokens; ++i) {
        for (int c = 0; c < n_embd; ++c) {
            hv[i*n_embd + c] = hit_value(i, c);
        }
    }
    ggml_backend_tensor_set(f.hits, hv.data(), 0, ggml_nbytes(f.hits));
    return true;
}

void set_ids(fixture & f, const std::vector<int32_t> & sel) { // [n_tokens][n_used]
    std::vector<int32_t> all(n_expert*n_tokens, -7); // the columns after n_used are not selected
    for (int t = 0; t < n_tokens; ++t) {
        for (int j = 0; j < n_used; ++j) {
            all[t*n_expert + j] = sel[t*n_used + j];
        }
    }
    ggml_backend_tensor_set(f.ids_all, all.data(), 0, ggml_nbytes(f.ids_all));
}

// computes the graph while a host thread serves the publish (serve = false: the thread only watches)
// returns the misses the host saw, -1 if the publish never came
int run(fixture & f, uint32_t want, const std::vector<int32_t> & sel, bool serve) {
    set_ids(f, sel);
    std::atomic<bool> done(false);
    int seen_miss = -1;
    std::thread host([&] {
        const auto t0 = std::chrono::steady_clock::now();
        while (load_word(f.mh.seq + il) != want) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) {
                store_word(f.mh.abort, 1); // let the device go
                return;
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const int32_t * info = f.mh.info + 4*il;
        seen_miss = info[1];
        check(info[0] == n_tokens && info[2] == n_used, "the publish info");
        const int32_t * ids = f.mh.ids + il*n_tokens*n_used;
        for (int i = 0; i < n_tokens*n_used; ++i) {
            check(ids[i] == sel[i], "the published ids");
        }
        if (seen_miss > 0) {
            const float * x = f.mh.x + il*n_tokens*n_embd;
            for (int i = 0; i < n_tokens*n_embd; ++i) {
                check(x[i] == (float) i, "the published input");
            }
            if (serve) {
                for (int i = 0; i < n_tokens*n_used; ++i) {
                    if (slot_of(sel[i]) < 0) {
                        for (int c = 0; c < n_embd; ++c) {
                            f.mh.y[i*n_embd + c] = host_value(sel[i], i / n_used, c);
                        }
                    }
                }
                store_word(f.mh.flag + il, want);
            }
        }
        // the device must finish in time, waiting or not
        while (!done.load()) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) {
                check(false, "the graph finished in time");
                store_word(f.mh.abort, 1);
                return;
            }
        }
    });
    const ggml_status st = ggml_backend_graph_compute(f.backend, f.gf);
    done.store(true);
    host.join();
    check(st == GGML_STATUS_SUCCESS, "the graph computed");
    return seen_miss;
}

void verify(fixture & f, const std::vector<int32_t> & sel) {
    std::vector<int32_t> pub(ggml_nelements(f.pub));
    ggml_backend_tensor_get(f.pub, pub.data(), 0, ggml_nbytes(f.pub));
    std::vector<float> out(ggml_nelements(f.out));
    ggml_backend_tensor_get(f.out, out.data(), 0, ggml_nbytes(f.out));
    const int n = n_tokens*n_used;
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        const int32_t s = slot_of(sel[i]);
        bad += pub[i] != (s >= 0 ? s : k_miss_slot);
        bad += pub[n + i] != (s >= 0 ? 0 : 1);
        for (int c = 0; c < n_embd; ++c) {
            const float want = s >= 0 ? hit_value(i, c) : host_value(sel[i], i / n_used, c);
            bad += out[i*n_embd + c] != want;
        }
    }
    check(bad == 0, "the slots, miss flags and gathered rows");
}

// prefill streaming (ggml_moe_host_stream_wait, ggml_moe_host_stream_done): a second backend of the device fills a
// weight that a matmul reads behind the wait; the hook sees wait, record and recorded, in order, at every compute
struct stream_state {
    ggml_backend_event_t copied = nullptr;
    ggml_backend_event_t used   = nullptr;
    std::vector<std::pair<int, int>> calls;
};

void * stream_hook(void * user, int phase, int layer) {
    auto * s = static_cast<stream_state *>(user);
    s->calls.emplace_back(phase, layer);
    if (phase == GGML_MOE_HOST_STREAM_WAIT) {
        return s->copied;
    }
    if (phase == GGML_MOE_HOST_STREAM_RECORD) {
        return s->used;
    }
    return nullptr;
}

void test_stream(ggml_backend_t backend) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    if (!props.caps.events) {
        printf("SKIP: prefill streaming needs device events\n");
        return;
    }
    ggml_backend_ptr copy(ggml_backend_dev_init(dev, nullptr));
    stream_state s;
    s.copied = ggml_backend_event_new(dev);
    s.used   = ggml_backend_event_new(dev);
    check(copy && s.copied && s.used, "a second backend and events");
    if (!copy || !s.copied || !s.used) {
        return;
    }

    ggml_moe_host mh = {};
    mh.stream      = stream_hook;
    mh.stream_user = &s;

    constexpr int K = 64;
    constexpr int N = 32;
    constexpr int M = 8;
    ggml_init_params params = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_tensor * w   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, K, N);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, K, M);
    ggml_tensor * ww  = ggml_moe_host_stream_wait(ctx.get(), w, &mh, il, 1);
    ggml_tensor * y   = ggml_mul_mat(ctx.get(), ww, x);
    ggml_tensor * out = ggml_moe_host_stream_done(ctx.get(), y, &mh, il);
    check(ggml_backend_supports_op(backend, ww) && ggml_backend_supports_op(backend, out), "the device supports the stream ops");
    check(ww->view_src == w && out->view_src == y, "the stream ops are views");
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    check(buf != nullptr, "the stream tensors are allocated");
    if (!buf) {
        ggml_backend_event_free(s.copied);
        ggml_backend_event_free(s.used);
        return;
    }

    std::vector<float> xv(K*M);
    for (int i = 0; i < K*M; ++i) {
        xv[i] = 0.01f*(i % 97);
    }
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));

    for (int pass = 0; pass < 2; ++pass) {
        std::vector<float> wv(K*N);
        for (int i = 0; i < K*N; ++i) {
            wv[i] = 0.001f*((i*7 + pass*13) % 101) - 0.05f;
        }
        // the weight arrives on the second backend's stream, then its event is recorded
        ggml_backend_tensor_set_async(copy.get(), w, wv.data(), 0, ggml_nbytes(w));
        ggml_backend_event_record(s.copied, copy.get());
        check(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "the stream graph computed");
        ggml_backend_event_synchronize(s.used);

        std::vector<float> yv(N*M);
        ggml_backend_tensor_get(out, yv.data(), 0, ggml_nbytes(out));
        double err = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += (double) wv[n*K + k]*xv[m*K + k];
                }
                err = std::max(err, std::fabs(ref - yv[m*N + n]));
            }
        }
        check(err < 1e-3, "the matmul read the streamed weight");
    }
    const std::vector<std::pair<int, int>> want = {
        { GGML_MOE_HOST_STREAM_WAIT, il }, { GGML_MOE_HOST_STREAM_RECORD, il }, { GGML_MOE_HOST_STREAM_RECORDED, il },
        { GGML_MOE_HOST_STREAM_WAIT, il }, { GGML_MOE_HOST_STREAM_RECORD, il }, { GGML_MOE_HOST_STREAM_RECORDED, il },
    };
    check(s.calls == want, "the stream hook phases, in order, at every compute");

    buf.reset();
    ggml_backend_event_free(s.copied);
    ggml_backend_event_free(s.used);
}

} // namespace

int main() {
    ggml_backend_load_all();

    // the CPU backend never computes the op: the MoE cache asks the backend before it builds the hosted layer or the
    // streamed layer (build_lookup, build_stream), so on such a backend both keep today's path; on machines without a
    // GPU this is the part of the test that runs
    {
        ggml_moe_host mh = {};
        mh.n_embd = n_embd;
        mh.n_used = n_used;
        mh.n_tokens = n_tokens;
        mh.stream = [](void *, int, int) -> void * { return nullptr; }; // never called: the ops are only asked about
        ggml_init_params params = { 12*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * x    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, n_tokens);
        ggml_tensor * ids  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n_tokens);
        ggml_tensor * res  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_expert);
        ggml_tensor * hits = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, n_used, n_tokens);
        ggml_tensor * w    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, n_embd, n_expert);
        ggml_tensor * pub  = ggml_moe_host_publish(ctx.get(), x, ids, res, &mh, il, k_miss_slot);
        ggml_tensor * out  = ggml_moe_host_gather(ctx.get(), pub, hits, &mh, il);
        ggml_tensor * wait = ggml_moe_host_stream_wait(ctx.get(), w, &mh, il, 0);
        ggml_tensor * done = ggml_moe_host_stream_done(ctx.get(), out, &mh, il);
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (cpu != nullptr) {
            check(!ggml_backend_supports_op(cpu, pub),  "the CPU backend does not support the publish");
            check(!ggml_backend_supports_op(cpu, out),  "the CPU backend does not support the gather");
            check(!ggml_backend_supports_op(cpu, wait), "the CPU backend does not support the stream wait");
            check(!ggml_backend_supports_op(cpu, done), "the CPU backend does not support the stream done");
            ggml_backend_free(cpu);
        }
    }

    // the ops keep the address of the fixture's ggml_moe_host: the fixture never moves
    std::unique_ptr<fixture> fp;
    for (size_t i = 0; i < ggml_backend_dev_count() && !fp; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        auto g = std::make_unique<fixture>();
        if (setup(*g, dev)) {
            fp = std::move(g);
            printf("device: %s\n", ggml_backend_dev_name(dev));
        } else if (g->backend != nullptr) {
            g->buf.reset();
            g->buf_host.reset();
            ggml_backend_free(g->backend);
        }
    }
    if (!fp) {
        printf("SKIP: no device supports GGML_OP_MOE_HOST\n");
        return 0;
    }
    fixture & f = *fp;

    // 1. misses in two tokens (experts 3, 1 and 5): the device waits for the host's rows
    const std::vector<int32_t> mixed = { 0, 3, 4, 6,   1, 2, 5, 8,   10, 12, 14, 2 };
    check(run(f, 1, mixed, true) == 3, "three misses published");
    verify(f, mixed);

    // 2. every expert cached: no wait, the host only sees the publish
    const std::vector<int32_t> cached = { 0, 2, 4, 6,   8, 10, 12, 14,   2, 4, 6, 8 };
    check(run(f, 2, cached, true) == 0, "no miss published");
    verify(f, cached);

    // 3. the host does not answer, the abort word lets the device go
    store_word(f.mh.abort, 1);
    check(run(f, 3, mixed, false) == 3, "misses published without an answer");
    store_word(f.mh.abort, 0);

    // 4. the protocol goes on after the abort
    check(run(f, 4, mixed, true) == 3, "the next publish after an abort");
    verify(f, mixed);

    std::vector<uint32_t> count(2*n_layer);
    ggml_backend_tensor_get(f.count, count.data(), 0, ggml_nbytes(f.count));
    check(count[il] == 4 && count[0] == 0, "the publish counts");

    // 5. prefill streaming
    test_stream(f.backend);

    f.buf.reset();
    f.buf_host.reset();
    ggml_backend_free(f.backend);

    if (n_fail > 0) {
        printf("FAILED: %d check(s)\n", n_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}

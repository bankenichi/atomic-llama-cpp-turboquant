// Glue (round K of the Basalt port, ledger row P13): batched copies through a page-locked staging buffer. Written for
// the fork; the reasons and the switch are in pinned-staging.cuh. Written by an AI agent (Claude Opus 5.5).

#include "pinned-staging.cuh"

#include "common.cuh"

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
bool ggml_cuda_staged_copy_n(int, bool, const ggml_tensor * const *, const void * const *, const size_t *, const size_t *,
        size_t, size_t) {
    return false;
}
#else

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

// a group closes once it holds this many bytes: the host copy of one group overlaps the DMA of the next ones
constexpr size_t kGroupBytes = 4u << 20;
// the buffer grows in steps of this size (fewer reallocations when payloads vary a little)
constexpr size_t kGrowBytes  = 16u << 20;

size_t staged_copy_capacity() {
    static const size_t cap = [] {
        const char * s   = getenv("GGML_CUDA_STAGED_COPY_MIB");
        const long long mib = s ? atoll(s) : 0;
        return mib > 0 ? (size_t) mib << 20 : (size_t) 0;
    }();
    return cap;
}

// one per device: the events belong to the device that was current when they were created
struct staging_buffer {
    std::mutex                mutex;
    unsigned char           * host = nullptr;
    size_t                    size = 0;
    std::vector<cudaEvent_t>  events;

    // a buffer of at least `bytes`, page-locked; false if it cannot be had (the caller then takes its own path)
    bool reserve(size_t bytes, size_t cap) {
        if (size >= bytes) {
            return true;
        }
        const size_t want = std::min(cap, (bytes + kGrowBytes - 1) / kGrowBytes * kGrowBytes);
        if (want < bytes) {
            return false;
        }
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            size = 0;
        }
        void * p = nullptr;
        const cudaError_t err = cudaHostAlloc(&p, want, cudaHostAllocPortable);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of page-locked staging memory: %s\n", __func__,
                    want / 1024.0 / 1024.0, cudaGetErrorString(err));
            return false;
        }
        host = (unsigned char *) p;
        size = want;
        return true;
    }

    cudaEvent_t event(size_t i) {
        while (events.size() <= i) {
            cudaEvent_t e;
            CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            events.push_back(e);
        }
        return events[i];
    }
};

staging_buffer & staging_for(int device) {
    static staging_buffer buffers[GGML_CUDA_MAX_DEVICES];
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    return buffers[device];
}

} // namespace

bool ggml_cuda_staged_copy_n(int device, bool to_host,
        const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors, size_t payload_bytes) {
    const size_t cap = staged_copy_capacity();
    if (cap == 0 || payload_bytes == 0 || payload_bytes > cap) {
        return false;
    }
    staging_buffer & st = staging_for(device);
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.reserve(payload_bytes, cap)) {
        return false;
    }
    cudaStream_t stream = cudaStreamPerThread;

    if (to_host) {
        // device -> staging in groups, one event per group; then each group staging -> destination once its event
        // has fired, while the later groups are still copying
        std::vector<size_t> group_end; // index one past the last tensor of each group
        size_t off   = 0;
        size_t group = 0;
        for (size_t i = 0; i < n_tensors; ++i) {
            if (sizes[i] == 0) {
                continue;
            }
            const char * src = (const char *) tensors[i]->data + offsets[i];
            CUDA_CHECK(cudaMemcpyAsync(st.host + off, src, sizes[i], cudaMemcpyDeviceToHost, stream));
            off   += sizes[i];
            group += sizes[i];
            if (group >= kGroupBytes) {
                CUDA_CHECK(cudaEventRecord(st.event(group_end.size()), stream));
                group_end.push_back(i + 1);
                group = 0;
            }
        }
        if (group > 0) {
            CUDA_CHECK(cudaEventRecord(st.event(group_end.size()), stream));
            group_end.push_back(n_tensors);
        }
        off = 0;
        size_t i = 0;
        for (size_t g = 0; g < group_end.size(); ++g) {
            CUDA_CHECK(cudaEventSynchronize(st.events[g]));
            for (; i < group_end[g]; ++i) {
                if (sizes[i] == 0) {
                    continue;
                }
                memcpy(const_cast<void *>(data[i]), st.host + off, sizes[i]);
                off += sizes[i];
            }
        }
    } else {
        // source -> staging on the host, each DMA staging -> device issued as soon as its bytes are there
        size_t off = 0;
        for (size_t i = 0; i < n_tensors; ++i) {
            if (sizes[i] == 0) {
                continue;
            }
            memcpy(st.host + off, data[i], sizes[i]);
            char * dst = (char *) tensors[i]->data + offsets[i];
            CUDA_CHECK(cudaMemcpyAsync(dst, st.host + off, sizes[i], cudaMemcpyHostToDevice, stream));
            off += sizes[i];
        }
    }
    // the staging buffer is reused by the next call: wait for every copy before the lock is released
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

#endif

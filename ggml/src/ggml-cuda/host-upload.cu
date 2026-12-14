// Port (round K3, D3 of the Basalt port): the small host inputs of a scheduler split in one kernel launch, see
// host-upload.cuh. The kernel is Basalt's copy_i32_segs_from_mapped_kernel (basalt/src/kernels/cuda/elementwise.cu,
// MIT); the units may be bytes here (a ggml input is any type and a view may start at any element). Written by an AI
// agent (Claude Opus 5.5).

#include "host-upload.cuh"

#include "ggml-backend-impl.h"

#include <cstdint>

namespace {

// Basalt's kMappedSegs is 6 (a verify window's input sections); a scheduler split has up to GGML_SCHED_MAX_SPLIT_INPUTS
// inputs, so the segments go 32 to a launch (the arguments stay well below the 4 KiB limit)
constexpr int k_host_upload_segs = 32;

struct host_upload_segs {
    char *       dst[k_host_upload_segs];
    const char * src[k_host_upload_segs];
    int          n[k_host_upload_segs];      // units
    int          unit[k_host_upload_segs];   // bytes a unit: 4 or 1
    int          count;
};

// Basalt's copy_i32_segs_from_mapped_kernel with a unit size per segment: a thread per unit, so the reads over the link
// overlap instead of following each other
__global__ void host_upload_segs_kernel(const host_upload_segs s) {
    int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    for (int k = 0; k < s.count; ++k) {
        if (i < s.n[k]) {
            if (s.unit[k] == 4) {
                ((int32_t *) s.dst[k])[i] = ((const volatile int32_t *) s.src[k])[i];
            } else {
                s.dst[k][i] = ((const volatile char *) s.src[k])[i];
            }
            return;
        }
        i -= s.n[k];
    }
}

bool device_has_uva(int device) {
    static int uva[GGML_CUDA_MAX_DEVICES] = {};   // 0 unknown, 1 yes, 2 no
    if (uva[device] == 0) {
        int v = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrUnifiedAddressing, device));
        uva[device] = v != 0 ? 1 : 2;
    }
    return uva[device] == 1;
}

} // namespace

bool ggml_backend_cuda_host_upload_batch(ggml_backend_t backend, int n, void * const * dst, const void * const * src,
                                         const size_t * nbytes) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    if (!device_has_uva(ctx->device)) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        // a launch counts units in an int
        if (nbytes[i] > (size_t) INT32_MAX) {
            return false;
        }
    }
    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();
    for (int i = 0; i < n; ) {
        host_upload_segs s = {};
        int64_t total = 0;
        for (; i < n && s.count < k_host_upload_segs; ++i) {
            if (nbytes[i] == 0) {
                continue;
            }
            const bool words = (((uintptr_t) dst[i] | (uintptr_t) src[i] | (uintptr_t) nbytes[i]) & 3) == 0;
            s.dst[s.count]  = (char *) dst[i];
            s.src[s.count]  = (const char *) src[i];
            s.unit[s.count] = words ? 4 : 1;
            s.n[s.count]    = (int) (words ? nbytes[i] / 4 : nbytes[i]);
            total += s.n[s.count];
            s.count++;
        }
        if (total == 0) {
            continue;
        }
        GGML_ASSERT(total <= INT32_MAX);
        host_upload_segs_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, stream>>>(s);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

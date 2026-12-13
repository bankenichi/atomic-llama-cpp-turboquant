// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file include/basalt/kernels/doorbell.cuh, with spin_pause from include/basalt/kernels/dp4a.hpp.
// Copyright (c) 2026 Jesús Gulfo. MIT License; see licenses/LICENSE-basalt.
// Changes in this port: spin_pause is defined here instead of including dp4a.hpp, and it pauses only on sm_70 and
// newer (__nanosleep does not exist before Volta; older GPUs spin without the pause).
#pragma once

#include <cuda/atomic>

#include <cstdint>

namespace basalt::kernels {

/// Yield the thread while a doorbell flag is being polled.  The length of the pause is a backoff hint, not a
/// contract.
__device__ __forceinline__ void spin_pause() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(100);
#endif
}

using DoorbellWord = cuda::atomic_ref<uint32_t, cuda::thread_scope_system>;

__device__ __forceinline__ uint32_t doorbell_load_relaxed(const uint32_t* word) {
    return DoorbellWord(*const_cast<uint32_t*>(word)).load(cuda::memory_order_relaxed);
}

__device__ __forceinline__ uint32_t doorbell_load_acquire(const uint32_t* word) {
    return DoorbellWord(*const_cast<uint32_t*>(word)).load(cuda::memory_order_acquire);
}

__device__ __forceinline__ void doorbell_store_relaxed(uint32_t* word, uint32_t value) {
    DoorbellWord(*word).store(value, cuda::memory_order_relaxed);
}

__device__ __forceinline__ void doorbell_store_release(uint32_t* word, uint32_t value) {
    DoorbellWord(*word).store(value, cuda::memory_order_release);
}

// A non-null abort word takes priority on each designated poll; abort_every is positive.
__device__ __forceinline__ bool doorbell_spin(const uint32_t* flag, uint32_t want, const uint32_t* abort, int abort_every) {
    int until_abort = abort_every;
    for (;;) {
        if (abort && --until_abort == 0) {
            if (doorbell_load_relaxed(abort)) return false;
            until_abort = abort_every;
        }
        if (doorbell_load_relaxed(flag) == want) {
            cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
            return true;
        }
        spin_pause();
    }
}

}  // namespace basalt::kernels

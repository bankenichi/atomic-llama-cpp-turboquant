// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file include/basalt/core/on_device.hpp. Copyright (c) 2026 Jesús Gulfo. MIT License; see licenses/LICENSE-basalt.
// Changes in this port: none.
#pragma once
// Multi-GPU: make `device` current for a scope and restore the caller's device after it.  An object that owns CUDA
// streams, graphs and buffers on one device (a verify stage, the drafter) wraps its public calls in this, so the
// caller's thread may be on any device.  A negative device, or the device already current, does nothing.

#include <cuda_runtime.h>

namespace basalt::core {

struct OnDevice {
    int previous = -1;
    explicit OnDevice(int device) {
        int cur = 0;
        if (device >= 0 && cudaGetDevice(&cur) == cudaSuccess && cur != device && cudaSetDevice(device) == cudaSuccess)
            previous = cur;
    }
    ~OnDevice() { if (previous >= 0) cudaSetDevice(previous); }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

}  // namespace basalt::core

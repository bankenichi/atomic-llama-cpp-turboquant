// Glue (round K0 of the Basalt port, src/basalt/PORTED.md): the one function of Basalt's core library that its shared
// CUDA targets call, basalt::core::plan_sms (src/prefill/mmq/mmq_host.cu: the stream-k split planned by a card's SM
// count), with plan_sms_device, which sets the planning card. Both bodies are Basalt's, unchanged, from
// src/core/device.cu of Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit
// c696074aa19b348df8efcdf2ce5da31f3a61293e. Copyright (c) 2026 Jesús Gulfo. MIT License; see licenses/LICENSE-basalt.
// The rest of device.cu (device listing, the device arena, link rates) is not brought: the fork has its own
// (ggml_cuda_info, ggml's buffers), and nothing in the shared targets calls it.
#include "basalt/core/device.hpp"

#include <cuda_runtime.h>

#include <atomic>

namespace basalt::core {

namespace {
std::atomic<int> g_plan_device{-1};   // plan_sms_device
std::atomic<int> g_plan_sms[64];      // per ordinal, 0 until read
}  // namespace

void plan_sms_device(int ordinal) { g_plan_device.store(ordinal, std::memory_order_relaxed); }

int plan_sms(int ordinal) {
    int dev = g_plan_device.load(std::memory_order_relaxed);
    if (dev < 0) dev = ordinal;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
    if (dev < 0 || dev >= 64) dev = 0;
    int v = g_plan_sms[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || v <= 0) {
            cudaGetLastError();
            v = 1;
        }
        g_plan_sms[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

}  // namespace basalt::core

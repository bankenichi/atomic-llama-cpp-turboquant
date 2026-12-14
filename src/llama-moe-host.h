#pragma once

// The host half of the hosted MoE (ggml_moe_host_publish in ggml.h): a thread that computes the misses of the MoE layers
// whose experts are in host memory with Basalt's CPU expert pool (src/basalt), while the device computes the experts in
// its cache. The MoE cache (llama-moe-cache.cpp) decides the residency between graphs; this file serves the doorbell.
// Written by an AI agent (Claude Opus 5.5) for the fork's owner.

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// the host experts of a layer
struct llama_moe_host_layer {
    const ggml_tensor * gate = nullptr; // gate experts, or the merged gate_up experts; nullptr if the layer is not hosted
    const ggml_tensor * up   = nullptr; // nullptr with merged gate_up experts
    const ggml_tensor * down = nullptr;
    bool scaled = false;                // the experts have weight scales (served only from a Basalt pack's blobs)
};

// the selected experts of a layer served in the last graph, for the admissions to the cache
struct llama_moe_host_served {
    int32_t il       = -1;
    int64_t n_tokens = 0;
    int32_t n_used   = 0;
    std::vector<int32_t> ids; // [n_tokens][n_used]
};

class llama_moe_host {
public:
    // most tokens a graph may publish per layer
    static constexpr int64_t max_tokens = 8;

    // nullptr, with the reason logged, if the build has no CPU expert pool, the CPU lacks its kernels, the device has no
    // mapped host memory, or no layer has an expert format the pool computes; layers is indexed by layer
    static std::unique_ptr<llama_moe_host> create(ggml_backend_t backend, ggml_backend_buffer_type_t buft,
            const std::vector<llama_moe_host_layer> & layers, int32_t n_expert, int32_t n_used);

    virtual ~llama_moe_host() = default;

    virtual bool layer_ok(int32_t il) const = 0;
    virtual int32_t n_used_max() const = 0;
    virtual const ggml_moe_host * desc() const = 0;
    virtual ggml_tensor * res() const = 0; // I32 [n_expert, n_layer] on the device

    // wait until the layers of the last armed graph are served; their selected experts go to served
    // returns false after a failure, the protocol is then reset (the device synchronized, the counts zeroed)
    virtual bool wait_idle(std::vector<llama_moe_host_served> & served) = 0;

    // whether the layers of the last armed graph are served (wait_idle would not wait)
    virtual bool idle() = 0;

    // after the armed graph failed to compute: the thread stops waiting for its publishes and the protocol is reset
    // (otherwise the next wait_idle waits for the 20 s timeout); a no-op when the thread is idle
    virtual void cancel() = 0;

    // the slot of each expert of each layer in the cache or -1, [n_layer][n_expert]: uploaded to res() on the backend
    // stream, and read by the thread for the next armed graph; call between wait_idle and arm. Only the layers
    // [l0, l1) are taken and uploaded (the others are as last set)
    virtual void set_residency(const std::vector<int32_t> & res, int32_t l0, int32_t l1) = 0;

    // the publishes of the next graph, in order; the thread serves them as the device makes them
    virtual void arm(const std::vector<int32_t> & layers) = 0;

    virtual void log_stats() const = 0;

    // the running totals in one line (LLAMA_MOE_CACHE_STATS): call when the thread is idle (after wait_idle)
    virtual std::string stats_str() const = 0;
};

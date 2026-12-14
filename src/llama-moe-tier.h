#pragma once

// Basalt's adaptive expert tier for the hosted MoE's cache: the ranking of one round's swaps is Basalt's own
// (SwapRanker::across, src/basalt/src/models/qwen4exp/serve/tier_rank.hpp, C++20, so it is compiled apart in
// llama-moe-tier.cpp); the rounds, the usage counts and the copies are the cache's (llama-moe-cache.cpp).
// Written by an AI agent (Claude Opus 5.5) for the fork's owner.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// one swap: expert `in` of `layer` takes the slot of expert `out` of `lout`, for a usage gain of `gain`
struct llama_moe_tier_swap {
    float   gain;
    int32_t layer, in, out, lout;
};

class llama_moe_tier {
public:
    virtual ~llama_moe_tier() = default;

    // the swaps of a round over every layer's experts (Basalt's across(): one cache whose slots take any layer's
    // expert); usage, res (a resident expert's slot, -1 otherwise) and profile (its profile rank, which orders ties)
    // have layers*experts entries; returns whether the round is saturated (at least `saturation` ranked pairs)
    virtual bool across(int64_t layers, int64_t experts, const float * usage, const int32_t * res, const int32_t * profile,
                        size_t base, size_t cap, size_t saturation, std::vector<llama_moe_tier_swap> & swaps) = 0;

    // nullptr in a build without Basalt's C++20 code (no CPU expert pool, so no hosted MoE either)
    static std::unique_ptr<llama_moe_tier> create();
};

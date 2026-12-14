// The hosted MoE cache's ranking of an adaptive round, with Basalt's SwapRanker (see llama-moe-tier.h).
// Written by an AI agent (Claude Opus 5.5) for the fork's owner.

#include "llama-moe-tier.h"

#ifdef LLAMA_BASALT_CPU_POOL

#include "basalt/src/models/qwen4exp/serve/tier_rank.hpp"

#include <span>

namespace {

namespace tier = basalt::models::qwen4exp::serve;

class llama_moe_tier_basalt : public llama_moe_tier {
public:
    bool across(int64_t layers, int64_t experts, const float * usage, const int32_t * res, const int32_t * profile,
                size_t base, size_t cap, size_t saturation, std::vector<llama_moe_tier_swap> & swaps) override {
        const size_t n = (size_t) layers * (size_t) experts;
        // one GPU: no peer tier and no loan's reserved experts (a loan's slots hold no expert while lent)
        const tier::SwapRankInput input = { layers, experts, std::span<const float>(usage, n), std::span<const int32_t>(res, n),
                                            std::span<const int32_t>(profile, n), {}, {} };
        const bool saturated = ranker.across(input, base, cap, saturation, ranked);
        swaps.clear();
        swaps.reserve(ranked.size());
        for (const tier::Swap & s : ranked) {
            swaps.push_back({ s.gain, s.layer, s.in, s.out, s.lout });
        }
        return saturated;
    }

private:
    tier::SwapRanker        ranker;
    std::vector<tier::Swap> ranked;
};

} // namespace

std::unique_ptr<llama_moe_tier> llama_moe_tier::create() {
    return std::make_unique<llama_moe_tier_basalt>();
}

#else

std::unique_ptr<llama_moe_tier> llama_moe_tier::create() {
    return nullptr;
}

#endif

#pragma once

// expert profiles for the MoE cache's warm start (--moe-cache-profile, --moe-cache-profile-save, docs/moe-cache.md):
// how often a cache lookup of each layer selects each expert, and how many lookups that rests on
//
// files read:
//   learned frequencies, as llama_moe_profile_serialize writes them (little endian):
//     char[4] "LMCP", u32 version (1), u32 n_layer, u32 n_expert, f64 weight[n_layer], f32 p[n_layer*n_expert]
//   rankings, most used first, which carry no frequencies:
//     Basalt v1: u32 1, n_layer, n_expert, n, n; n x (u16 layer, u16 expert); n x u32 rank   (n = n_layer*n_expert)
//     Strata STRP: char[4] "STRP", u32 1, n_layer, n_expert, slots, n; n x (u16 layer, u16 expert); [rank table]
//                  (common/expert-profile.h)

#include <cstdint>
#include <string>
#include <vector>

struct llama_moe_profile {
    int32_t n_layer  = 0;
    int32_t n_expert = 0;
    std::vector<double> weight; // [n_layer] lookups behind the frequencies of each layer
    std::vector<float>  p;      // [n_layer*n_expert] share of the lookups of the layer that selected the expert

    void init(int32_t n_layer, int32_t n_expert);
    bool empty() const { return n_layer == 0; }
};

enum llama_moe_profile_kind {
    LLAMA_MOE_PROFILE_LEARNED,
    LLAMA_MOE_PROFILE_RANKING_BASALT,
    LLAMA_MOE_PROFILE_RANKING_STRATA,
    LLAMA_MOE_PROFILE_LAYER_ORDER, // a ranking in plain layer order: no routing information, out is left empty
};

const char * llama_moe_profile_kind_name(llama_moe_profile_kind kind);

// a ranking stands for this many lookups per layer when a learned profile is merged on top of it
constexpr double LLAMA_MOE_PROFILE_RANKING_WEIGHT = 256.0;
// the lookups a merged profile keeps per layer, so that later sessions still move it
constexpr double LLAMA_MOE_PROFILE_MAX_WEIGHT = 1048576.0;

// parse a profile file for a model of n_layer layers with n_expert experts, n_used selected per token
// layers past the file's stay empty (weight 0), layers of the file past n_layer are dropped
// a ranking gets shares falling linearly with the rank over all experts of all layers, from twice the mean
// (n_used/n_expert) to 0, and LLAMA_MOE_PROFILE_RANKING_WEIGHT lookups per layer
// throws std::runtime_error if the data is not a valid profile for n_expert experts
llama_moe_profile_kind llama_moe_profile_parse(const std::vector<uint8_t> & data, int32_t n_layer, int32_t n_expert, int32_t n_used,
        llama_moe_profile & out);

// add the lookups of a session to layer il: n_plans lookups, n_picked[e] of them selected expert e
// the shares become the lookup-weighted mean, the weight is capped at LLAMA_MOE_PROFILE_MAX_WEIGHT
void llama_moe_profile_merge(llama_moe_profile & prof, int32_t il, int64_t n_plans, const int64_t * n_picked);

// the learned-frequency file of a profile
std::vector<uint8_t> llama_moe_profile_serialize(const llama_moe_profile & prof);

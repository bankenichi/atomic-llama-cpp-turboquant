#pragma once

// expert profiles for the MoE cache's warm start (--moe-cache-profile, --moe-cache-profile-save, docs/moe-cache.md):
// for each layer, the share of its tokens that select each expert, and how many tokens that rests on
// (the cache counts the tokens of its lookups, ubatches of up to 32 tokens; a token selects n_used experts, so the
// shares of a layer sum to n_used)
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
    int32_t n_layer      = 0; // the model's layers
    int32_t n_expert     = 0;
    int64_t n_layer_file = 0; // the layers of the file it was parsed from
    std::vector<double> weight; // [n_layer] tokens behind the shares of each layer
    std::vector<float>  p;      // [n_layer*n_expert] share of the tokens of the layer that selected the expert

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

// a ranking stands for this many tokens per layer when a learned profile is merged on top of it
constexpr double LLAMA_MOE_PROFILE_RANKING_WEIGHT = 256.0;
// the tokens a merged profile keeps per layer, so that later sessions still move it
constexpr double LLAMA_MOE_PROFILE_MAX_WEIGHT = 1048576.0;
// the most layers a file may declare (rankings store the layer in 16 bits); checked before anything is allocated
constexpr int64_t LLAMA_MOE_PROFILE_MAX_LAYERS = 65536;

// parse a profile file for a model of n_layer layers with n_expert experts, n_used selected per token
// layers past the file's stay empty (weight 0), layers of the file past n_layer are dropped
// a ranking gets shares falling linearly with the rank over all experts of all layers, from twice the mean
// (n_used/n_expert) to 0, and LLAMA_MOE_PROFILE_RANKING_WEIGHT tokens per layer; a ranking in layer order (at
// least the first n_expert entries) is reported as LLAMA_MOE_PROFILE_LAYER_ORDER and not used
// weights are capped at LLAMA_MOE_PROFILE_MAX_WEIGHT
// throws std::runtime_error if the data is not a valid profile for n_expert experts
llama_moe_profile_kind llama_moe_profile_parse(const std::vector<uint8_t> & data, int32_t n_layer, int32_t n_expert, int32_t n_used,
        llama_moe_profile & out);

// add the tokens of a session to layer il: n_tokens tokens, n_picked[e] of them selected expert e
// the shares become the token-weighted mean, the weight is capped at LLAMA_MOE_PROFILE_MAX_WEIGHT
void llama_moe_profile_merge(llama_moe_profile & prof, int32_t il, int64_t n_tokens, const int64_t * n_picked);

// the learned-frequency file of a profile
std::vector<uint8_t> llama_moe_profile_serialize(const llama_moe_profile & prof);

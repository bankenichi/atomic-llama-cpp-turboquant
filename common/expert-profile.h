#pragma once

// MoE expert profile files of the Strata engine (MIT; terminal/tools/make_profile.py writes them, its
// --expert-profile-save too), e.g. expert-profile-40x256.bin next to a model: a ranking of (layer, expert) pairs,
// most used first, that a MoE cache can be filled from before the first request instead of on first use.
// Format and the files seen so far: docs/development/qwen4-35b-a3b.md ("Expert profile").
//
// This is a reader for tools; the MoE cache reads these files itself for its warm start (--moe-cache-profile, in
// src/llama-moe-cache.cpp, next to Basalt's v1 rankings and its own learned frequencies; see docs/moe-cache.md).
//
// Layout, little endian (read as host order: a little-endian host is assumed):
//   char[4]  "STRP"
//   u32      version (1)
//   u32      n_layer, n_expert
//   u32      slots      the cache size the profile was made for, in experts
//   u32      n_ranked   <= slots
//   n_ranked x (u16 layer, u16 expert)   the ranking, most used first
//   n_layer x n_expert x i32             each pair's rank in that list, -1 if it is not ranked
//                                        (optional for this reader: the version-1 reader in Strata stops after the ranking)

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct common_expert_profile {
    uint32_t version  = 0;
    uint32_t n_layer  = 0;
    uint32_t n_expert = 0;
    uint32_t slots    = 0;

    std::vector<std::pair<int32_t, int32_t>> ranked; // (layer, expert), most used first

    // rank of each (layer, expert) pair, -1 if not ranked: [il*n_expert + e]; built from `ranked` (the file's table,
    // when present, must agree)
    std::vector<int32_t> rank;

    bool has_table = false; // the file carries the rank table

    // the ranking is layer 0's experts in order, then layer 1's, ...: it carries no routing information (the profile
    // shipped with a model whose experts all fit its reference card looks like this), so a cache smaller than the
    // whole model should not be filled from it
    bool is_layer_order() const;

    int32_t rank_of(int32_t il, int32_t e) const {
        return rank.empty() ? -1 : rank[(size_t) il*n_expert + e];
    }
};

// reads and validates a profile file; on failure returns false and sets err
bool common_expert_profile_load(const std::string & path, common_expert_profile & out, std::string & err);

// the profile is for a model with n_layer MoE layers of n_expert experts (counting the layers the way the file does:
// all of the model's layers, dense ones included); on failure returns false and sets err
bool common_expert_profile_check(const common_expert_profile & prof, uint32_t n_layer, uint32_t n_expert, std::string & err);

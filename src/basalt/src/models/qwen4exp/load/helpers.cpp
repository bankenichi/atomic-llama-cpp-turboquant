// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file src/models/qwen4exp/load/helpers.cpp. Copyright (c) 2026 Jesús Gulfo. MIT License; see licenses/LICENSE-basalt.
// Changes in this port: only stream_all_min_for_gbps is taken, with its comment (the other helpers belong to Basalt's
// loader and session code, not ported); the includes are cut to what it uses.
#include "helpers.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::qwen4exp::generate {

// The chunk size from which one card streams every expert, for a link measured at `gbps`.  Streaming them all costs
// one pass of the non-resident experts over the link and leaves the CPU pool idle; a routed chunk moves only the
// share the pool does not take, and the pool's time grows with the chunk.  The crossover therefore moves up as the
// link slows: `base` from 50 GB/s up, below that in inverse proportion to the bandwidth, in steps of 1024 tokens,
// at most `cap`.
int64_t stream_all_min_for_gbps(double gbps, int64_t base, int64_t cap) {
    if (gbps <= 0.0 || gbps >= 50.0) return base;
    const int64_t t = (int64_t) std::ceil((double) base * 50.0 / gbps / 1024.0) * 1024;
    return std::clamp<int64_t>(t, base, cap);
}

}  // namespace basalt::models::qwen4exp::generate

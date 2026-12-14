// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file src/models/qwen4exp/load/helpers.hpp. Copyright (c) 2026 Jesús Gulfo. MIT License; see licenses/LICENSE-basalt.
// Changes in this port: only adapt_swaps_for_gbps and stream_all_min_for_gbps are taken (the other helpers belong to
// Basalt's loader and session code, not ported); the includes and namespace aliases are cut to <cstdint>.
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp::generate {

int adapt_swaps_for_gbps(double gbps, int base, int floor);
int64_t stream_all_min_for_gbps(double gbps, int64_t base, int64_t cap);

}  // namespace basalt::models::qwen4exp::generate

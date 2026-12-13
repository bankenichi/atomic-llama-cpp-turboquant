// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file include/basalt/kernels/dp4a.hpp. Copyright (c) 2026 Jesús Gulfo. MIT License; see licenses/LICENSE-basalt.
// Changes in this port: none.
// include/basalt/kernels/dp4a.hpp - the byte-wise dot product and the doorbell pause the kernels share.
#pragma once

#include <cstdint>

#define DP4A(a, b, c) __dp4a((a), (b), (c))

/// Yield the thread while a doorbell flag is being polled.  The length of the pause is a backoff hint, not a
/// contract.
__device__ __forceinline__ void spin_pause() {
    __nanosleep(100);
}

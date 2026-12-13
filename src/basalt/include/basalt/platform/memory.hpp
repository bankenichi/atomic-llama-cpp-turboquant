// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file include/basalt/platform/memory.hpp. Copyright (c) 2026 Jesús Gulfo. MIT License; see licenses/LICENSE-basalt.
// Changes in this port: only alloc_aligned and free_aligned are taken (the rest of the header, residency locking,
// huge pages and read-ahead advice, comes with the round that ports its users); the includes are cut to theirs.
// include/basalt/platform/memory.hpp - keep a large host region resident.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::platform {

/// Host memory whose address is a multiple of `alignment`, which has to be a power of two: a range registered with
/// the driver as a whole, or filled by reads that bypass the OS cache, needs its first byte on a boundary.
/// `free_aligned` releases what this returns, and only what this returns. nullptr when the memory is not there.
void* alloc_aligned(size_t bytes, size_t alignment);
/// The matching release for `alloc_aligned`. A null is fine.
void free_aligned(void* p);

}  // namespace basalt::platform

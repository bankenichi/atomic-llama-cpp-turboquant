// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file include/basalt/models/qwen4exp/prefill/prefill.hpp. Copyright (c) 2026 Jesús Gulfo. MIT License; see
// licenses/LICENSE-basalt.
// Changes in this port: only the stream-all chunk sizes of class Prefill are taken (kStreamAllMinDefault,
// kStreamAllMinPeer, kStreamAllMinCap with their comments), in a struct of the same name; the rest of the class (the
// prefill engine) is not ported, and its includes are cut to <cstdint>.
#pragma once

#include <cstdint>

namespace basalt::prefill {

struct Prefill {
    /// The chunk size from which every expert streams (below it only the routed experts are staged and the peer card
    /// computes the rows of its own); before init, which sizes the buffers by it.  One card: every expert is routed
    /// from a few hundred tokens on, so streaming them all costs the same as staging the routed ones and spares each
    /// layer's host sync.  With a second card (kStreamAllMinPeer) the chunks below it keep the peer's share.
    static constexpr int64_t kStreamAllMinDefault = 2048;
    static constexpr int64_t kStreamAllMinPeer = 6144;
    /// One card on a slow link raises the size with the link's time per pass (load/helpers' stream_all_min_for_gbps),
    /// at most this: the largest chunk `auto` reads when experts stream from RAM stays streamed.
    static constexpr int64_t kStreamAllMinCap = 16384;
};

}  // namespace basalt::prefill

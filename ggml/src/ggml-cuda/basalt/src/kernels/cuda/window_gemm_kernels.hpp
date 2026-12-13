// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file src/kernels/cuda/window_gemm_kernels.hpp. Copyright (c) 2026 Jesús Gulfo. MIT License; see licenses/LICENSE-basalt.
// Basalt credits ggml and llama.cpp (https://github.com/ggml-org/ggml, MIT) for kernels adapted in src/kernels/cuda/; see licenses/THIRD_PARTY_LICENSES-basalt.
// Changes in this port: none.
// src/kernels/cuda/window_gemm_kernels.hpp - the decode window products' kernel instantiations, one .cu per format.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#pragma once

#include "window_gemm.cuh"

namespace basalt::kernels::wgemm::detail {

/// The kernel for windows of up to 8 (nt 1), 16 (nt 2), 32 (nt 4) or 64 (nt 8: two warps a row tile, four tiles each) rows.  Every nt of a kind has the same block shape;
/// F8 with kw warps on K slices (window_gemm_sliced.cuh).
const Kernel& f8(int kw, int nt);
const Kernel& bf16(int nt);
const Kernel& q8(int nt);
const Kernel& nvfp4(int nt);
const Kernel& nvfp4_swiglu(int nt);

template <int F, int RS, int NM, int CH, int ST, int NT, int MW, int CS = 1> Kernel make_kernel() {
    using C = Cfg<F, RS, NM, CH, ST>;
    Kernel k;
    k.fn = wgemm_kernel<F, RS, NM, CH, ST, NT, MW, CS>;
    k.threads = C::kThreads * CS / MW;
    k.smem = C::kSmem;
    k.rs = RS;
    k.ch = CH;
    k.nm = NM;
    return k;
}

}  // namespace basalt::kernels::wgemm::detail

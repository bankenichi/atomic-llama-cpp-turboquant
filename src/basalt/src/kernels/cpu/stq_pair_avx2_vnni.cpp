// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file src/kernels/cpu/stq_pair_avx2_vnni.cpp. Copyright (c) 2026 Jesús Gulfo. MIT License; see licenses/LICENSE-basalt.
// Changes in this port: none.
// src/kernels/cpu/stq_pair_avx2_vnni.cpp - stq_pair_avx2.cpp built for AVX-VNNI (`vpdpwssd` fuses `vpmaddwd + vpaddd`).
// Bit-exact with the base AVX2 kernel (quarter-wise int32 accumulation never saturates). Only called behind cpu_avxvnni_ok().
#define BASALT_STQ_VNNI 1
#include "stq_pair_avx2.cpp"

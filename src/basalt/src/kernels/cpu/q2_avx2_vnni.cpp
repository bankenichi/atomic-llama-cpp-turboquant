// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file src/kernels/cpu/q2_avx2_vnni.cpp. Copyright (c) 2026 Jesús Gulfo. MIT License; see licenses/LICENSE-basalt.
// Changes in this port: none.
// src/kernels/cpu/q2_avx2_vnni.cpp - q2_avx2_rows.inc built for AVX-VNNI: the same rows, the u8 x s8 products summed four
// at a time by one instruction.  Only called behind cpu_avxvnni_ok().
#include "basalt/kernels/cpu/expert.hpp"

#include <immintrin.h>

#include <cstring>

#define BASALT_Q2_VNNI 1
#define BASALT_Q2_EXPORT(name) name##_vnni
#include "q2_avx2_rows.inc"

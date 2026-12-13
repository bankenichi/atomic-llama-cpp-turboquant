// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file src/kernels/cpu/nvfp4_avx2_vnni.cpp. Copyright (c) 2026 Jesús Gulfo. MIT License; see licenses/LICENSE-basalt.
// Changes in this port: none.
// src/kernels/cpu/nvfp4_avx2_vnni.cpp - nvfp4_avx2_rows.inc built for AVX-VNNI-INT8: the same rows, the signed int8
// products summed directly into int32 by `vpdpbssd`.  Only called behind cpu_avxvnni_int8_ok(); a CPU with AVX-VNNI
// only gets nvfp4_avx2_dpbusd.cpp's build.

#include "basalt/kernels/cpu/nvfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#define BASALT_NVFP4_VNNI_INT8 1
#define BASALT_NVFP4_VNNI 0
#define BASALT_NVFP4_EXPORT(name) name##_vnni
#include "nvfp4_avx2_rows.inc"

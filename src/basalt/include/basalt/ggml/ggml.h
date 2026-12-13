// Ported from Basalt v0.7.2 (https://github.com/jesdga95/basalt), commit c696074aa19b348df8efcdf2ce5da31f3a61293e,
// file include/basalt/ggml/ggml.h: ggml code that Basalt extracted from llama.cpp; its notice follows (MIT; the
// THIRD_PARTY_LICENSES it names is Basalt's file: in this repository the ggml licence is LICENSE).
// Changes in this port: every function this extracted ggml defines with external linkage is renamed with a basalt_
// prefix (a block of macros after the include guard), so that it links beside the fork's own ggml, whose functions
// have the same names.
// SPDX-License-Identifier: MIT
// The part of ggml's type and quantization API that Basalt uses: the type ids, block size and row size of each
// format, float conversion, reference (de)quantization, and the CPU row dot products with their activation
// quantizers.  Declarations follow ggml.h / ggml-cpu.h of llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d
// (https://github.com/ggml-org/llama.cpp).  Copyright (c) 2023-2026 The ggml authors.  MIT licence: see
// THIRD_PARTY_LICENSES.
#pragma once

// Fork port: this extracted ggml links into libllama beside the fork's own ggml, which defines functions with the
// same names, so every function it defines with external linkage takes a basalt_ prefix here. The per-ISA names
// that Basalt's CMake maps the base names to (ggml_get_type_traits_cpu=..._avx2 and so on) are renamed as well; a
// base name already defined on the command line is left to that definition.
#define dequantize_row_iq1_m basalt_dequantize_row_iq1_m
#define dequantize_row_iq1_s basalt_dequantize_row_iq1_s
#define dequantize_row_iq2_s basalt_dequantize_row_iq2_s
#define dequantize_row_iq2_xs basalt_dequantize_row_iq2_xs
#define dequantize_row_iq2_xxs basalt_dequantize_row_iq2_xxs
#define dequantize_row_iq3_s basalt_dequantize_row_iq3_s
#define dequantize_row_iq3_xxs basalt_dequantize_row_iq3_xxs
#define dequantize_row_iq4_nl basalt_dequantize_row_iq4_nl
#define dequantize_row_iq4_xs basalt_dequantize_row_iq4_xs
#define dequantize_row_mxfp4 basalt_dequantize_row_mxfp4
#define dequantize_row_mxfp8 basalt_dequantize_row_mxfp8
#define dequantize_row_nvfp4 basalt_dequantize_row_nvfp4
#define dequantize_row_q2_0 basalt_dequantize_row_q2_0
#define dequantize_row_q2_K basalt_dequantize_row_q2_K
#define dequantize_row_q3_K basalt_dequantize_row_q3_K
#define dequantize_row_q4_K basalt_dequantize_row_q4_K
#define dequantize_row_q5_0 basalt_dequantize_row_q5_0
#define dequantize_row_q5_1 basalt_dequantize_row_q5_1
#define dequantize_row_q5_K basalt_dequantize_row_q5_K
#define dequantize_row_q6_K basalt_dequantize_row_q6_K
#define dequantize_row_q8_0 basalt_dequantize_row_q8_0
#define quantize_row_mxfp4_ref basalt_quantize_row_mxfp4_ref
#define quantize_row_mxfp8_ref basalt_quantize_row_mxfp8_ref
#define quantize_row_nvfp4_ref basalt_quantize_row_nvfp4_ref
#define quantize_row_q2_0_ref basalt_quantize_row_q2_0_ref
#define quantize_row_q2_K_ref basalt_quantize_row_q2_K_ref
#define quantize_row_q3_K_ref basalt_quantize_row_q3_K_ref
#define quantize_row_q4_K_ref basalt_quantize_row_q4_K_ref
#define quantize_row_q5_0_ref basalt_quantize_row_q5_0_ref
#define quantize_row_q5_1_ref basalt_quantize_row_q5_1_ref
#define quantize_row_q5_K_ref basalt_quantize_row_q5_K_ref
#define quantize_row_q6_K_ref basalt_quantize_row_q6_K_ref
#define quantize_row_q8_0_ref basalt_quantize_row_q8_0_ref
#define quantize_row_q8_1_ref basalt_quantize_row_q8_1_ref
#define quantize_row_q8_K_ref basalt_quantize_row_q8_K_ref
#define ggml_blck_size basalt_ggml_blck_size
#define ggml_fp16_to_fp32 basalt_ggml_fp16_to_fp32
#define ggml_fp32_to_fp16 basalt_ggml_fp32_to_fp16
#define ggml_get_type_traits basalt_ggml_get_type_traits
#define ggml_quantize_chunk basalt_ggml_quantize_chunk
#define ggml_row_size basalt_ggml_row_size
#define ggml_type_name basalt_ggml_type_name
#define ggml_type_size basalt_ggml_type_size
#define ggml_vec_dot_mxfp4_q8_0_ref basalt_ggml_vec_dot_mxfp4_q8_0_ref
#define ggml_vec_dot_mxfp8_q8_0_ref basalt_ggml_vec_dot_mxfp8_q8_0_ref
#define ggml_vec_dot_nvfp4_q8_0_ref basalt_ggml_vec_dot_nvfp4_q8_0_ref
#define ggml_get_type_traits_cpu_avx2 basalt_ggml_get_type_traits_cpu_avx2
#define ggml_get_type_traits_cpu_avx512 basalt_ggml_get_type_traits_cpu_avx512
#define ggml_get_type_traits_cpu_neon basalt_ggml_get_type_traits_cpu_neon
#define ggml_mxfp8_q8_0_prep_avx2 basalt_ggml_mxfp8_q8_0_prep_avx2
#define ggml_mxfp8_q8_0_prep_avx512 basalt_ggml_mxfp8_q8_0_prep_avx512
#define ggml_mxfp8_q8_0_prep_neon basalt_ggml_mxfp8_q8_0_prep_neon
#define ggml_mxfp8_q8_0_rows_avx2 basalt_ggml_mxfp8_q8_0_rows_avx2
#define ggml_mxfp8_q8_0_rows_avx512 basalt_ggml_mxfp8_q8_0_rows_avx512
#define ggml_mxfp8_q8_0_rows_neon basalt_ggml_mxfp8_q8_0_rows_neon
#define ggml_vec_dot_mxfp8_q8_0_scalar_avx2 basalt_ggml_vec_dot_mxfp8_q8_0_scalar_avx2
#define ggml_vec_dot_mxfp8_q8_0_scalar_avx512 basalt_ggml_vec_dot_mxfp8_q8_0_scalar_avx512
#define ggml_vec_dot_mxfp8_q8_0_scalar_neon basalt_ggml_vec_dot_mxfp8_q8_0_scalar_neon
#ifndef ggml_get_type_traits_cpu
#define ggml_get_type_traits_cpu basalt_ggml_get_type_traits_cpu
#endif
#ifndef ggml_mxfp8_q8_0_prep
#define ggml_mxfp8_q8_0_prep basalt_ggml_mxfp8_q8_0_prep
#endif
#ifndef ggml_mxfp8_q8_0_rows
#define ggml_mxfp8_q8_0_rows basalt_ggml_mxfp8_q8_0_rows
#endif
#ifndef ggml_vec_dot_mxfp8_q8_0_scalar
#define ggml_vec_dot_mxfp8_q8_0_scalar basalt_ggml_vec_dot_mxfp8_q8_0_scalar
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__cplusplus)
#define GGML_RESTRICT __restrict
#else
#define GGML_RESTRICT restrict
#endif

// Ids are the GGUF tensor type numbers.
enum ggml_type {
    GGML_TYPE_Q5_0 = 6,
    GGML_TYPE_Q5_1 = 7,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q8_1 = 9,
    GGML_TYPE_Q2_K = 10,
    GGML_TYPE_Q3_K = 11,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_Q8_K = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S = 19,
    GGML_TYPE_IQ4_NL = 20,
    GGML_TYPE_IQ3_S = 21,
    GGML_TYPE_IQ2_S = 22,
    GGML_TYPE_IQ4_XS = 23,
    GGML_TYPE_IQ1_M = 29,
    GGML_TYPE_MXFP4 = 39,
    GGML_TYPE_NVFP4 = 40,
    GGML_TYPE_Q2_0 = 42,
    GGML_TYPE_MXFP8 = 46,
    GGML_TYPE_COUNT = 47,
};

typedef uint16_t ggml_fp16_t;

float ggml_fp16_to_fp32(ggml_fp16_t x);
ggml_fp16_t ggml_fp32_to_fp16(float x);

// nullptr / 0 for an id this build does not carry
int64_t ggml_blck_size(enum ggml_type type);
size_t ggml_type_size(enum ggml_type type);
size_t ggml_row_size(enum ggml_type type, int64_t ne);
const char* ggml_type_name(enum ggml_type type);

typedef void (*ggml_to_float_t)(const void* GGML_RESTRICT x, float* GGML_RESTRICT y, int64_t k);
typedef void (*ggml_from_float_t)(const float* GGML_RESTRICT x, void* GGML_RESTRICT y, int64_t k);

struct ggml_type_traits {
    const char* type_name;
    int64_t blck_size;
    size_t type_size;
    ggml_to_float_t to_float;
    ggml_from_float_t from_float_ref;
};

// nullptr for an id this build does not carry
const struct ggml_type_traits* ggml_get_type_traits(enum ggml_type type);

// Quantizes `nrows` rows of `n_per_row` floats (no importance matrix); returns the bytes written.
// Only the legacy and K formats are supported; the i-quant formats are read, never written.
size_t ggml_quantize_chunk(enum ggml_type type, const float* src, void* dst, int64_t start, int64_t nrows,
                           int64_t n_per_row);

typedef void (*ggml_vec_dot_t)(int n, float* GGML_RESTRICT s, size_t bs, const void* GGML_RESTRICT x, size_t bx,
                               const void* GGML_RESTRICT y, size_t by, int nrc);

struct ggml_type_traits_cpu {
    ggml_from_float_t from_float;  // quantizes an activation row to `type`; nullptr if it is not an activation type
    ggml_vec_dot_t vec_dot;        // weight row (this type) . activation row (vec_dot_type); nullptr if none
    enum ggml_type vec_dot_type;
    int64_t nrows;
};

// The dot products run on the widest x86 vector unit the CPU has (AVX-512 build, else AVX2), or on NEON with the dot
// product on Arm64.  nullptr for a type without a dot product, and for every type on a CPU with none of them.
const struct ggml_type_traits_cpu* ggml_get_type_traits_cpu(enum ggml_type type);
// Each instruction set's table, whatever this CPU has (parity tests compare them).
const struct ggml_type_traits_cpu* ggml_get_type_traits_cpu_avx2(enum ggml_type type);
const struct ggml_type_traits_cpu* ggml_get_type_traits_cpu_avx512(enum ggml_type type);
// The Arm64 build's table (ggml_cpu_dots_neon.c); the two above exist on x86-64 only, this one on Arm64 only.
const struct ggml_type_traits_cpu* ggml_get_type_traits_cpu_neon(enum ggml_type type);

// MXFP8 rows (type 46) with the activation converted once: `prep` turns a Q8_0 row (n a multiple of 128) into
// n / 128 * GGML_MXFP8_PREP_BLOCK floats in the layout of the instruction set that made it, and `rows` takes `nt` (at
// most 8) such rows against the weight rows [r0, r1) `stride` bytes apart: out[t][r] is the bits of the table's
// vec_dot of the weight row r and the token t's Q8_0 row, whatever `nt` is.  Each weight block is decoded once for
// all the tokens.  The plain names pick the widest set this CPU has; the suffixed ones are each set's own (parity
// tests and benchmarks; `_neon` exists on Arm64 only, the AVX ones on x86-64 only), and `_scalar_` is the table-lookup row the vector rows equal.
#define GGML_MXFP8_PREP_BLOCK 144
void ggml_mxfp8_q8_0_prep(int n, const void* y, float* out);
void ggml_mxfp8_q8_0_rows(int n, const void* w, size_t stride, const float* const* prep, int nt, float* const* out, int r0,
                          int r1);
void ggml_mxfp8_q8_0_prep_avx2(int n, const void* y, float* out);
void ggml_mxfp8_q8_0_rows_avx2(int n, const void* w, size_t stride, const float* const* prep, int nt, float* const* out,
                               int r0, int r1);
void ggml_mxfp8_q8_0_prep_avx512(int n, const void* y, float* out);
void ggml_mxfp8_q8_0_rows_avx512(int n, const void* w, size_t stride, const float* const* prep, int nt,
                                 float* const* out, int r0, int r1);
void ggml_mxfp8_q8_0_prep_neon(int n, const void* y, float* out);
void ggml_mxfp8_q8_0_rows_neon(int n, const void* w, size_t stride, const float* const* prep, int nt, float* const* out,
                               int r0, int r1);
void ggml_vec_dot_mxfp8_q8_0_scalar_neon(int n, float* s, const void* x, const void* y);
void ggml_vec_dot_mxfp8_q8_0_scalar_avx2(int n, float* s, const void* x, const void* y);
void ggml_vec_dot_mxfp8_q8_0_scalar_avx512(int n, float* s, const void* x, const void* y);

// NVFP4 / MXFP8 row . Q8_0 row in plain C: the reference for the SIMD vec_dot (ggml_quants.c).
void ggml_vec_dot_nvfp4_q8_0_ref(int n, float* GGML_RESTRICT s, const void* GGML_RESTRICT x, const void* GGML_RESTRICT y);
void ggml_vec_dot_mxfp8_q8_0_ref(int n, float* GGML_RESTRICT s, const void* GGML_RESTRICT x, const void* GGML_RESTRICT y);

// MXFP4 row . Q8_0 row in plain C (ggml's scalar fallback): the reference for the SIMD vec_dot (ggml_quants.c).
void ggml_vec_dot_mxfp4_q8_0_ref(int n, float* GGML_RESTRICT s, const void* GGML_RESTRICT x, const void* GGML_RESTRICT y);

#if defined(__cplusplus)
}
#endif

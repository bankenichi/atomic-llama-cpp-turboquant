// Fork addition (round K of the Basalt port, the fork's own weight types; src/basalt/PORTED.md): the fork's block types
// as formats of Basalt's routed-expert kernels, specialisations of iq_kernels.cu's Fmt beside Basalt's own. iq_kernels.cu
// includes this file inside its namespace, after Basalt's formats, where the build defines BASALT_FORK_FMTS (the hook
// is the one change to that file). Each dot takes one part of a weight block against Basalt's q8_1 rows ({d, sum of the
// values} per 32), with the (row, activation, block, part) arguments of Basalt's Fmt dots, so the grouped kernels run
// these types as they run Basalt's.
//
// The dots of Q4_0, Q4_1, Q1_0, PQ1_0 and PQ2_0 are the CUDA branches of the fork's ggml-cuda/vecdotq.cuh, unchanged but
// for names. New code: PTQ1_0 (the fork's CUDA dot reads a q8_1 variant that carries exact integer sums; this one sums
// the activation values itself, as the fork's HIP and MUSA branches do). TQ1_0 and TQ2_0 are not here: ggml-cuda has no
// path for them at all (docs/development/basalt-port.md, coverage). Written by an AI agent (Claude Opus 5.5).
//
// Uses from iq_kernels.cu: Fmt, block_q4_0, block_q8_1, QI4_0, QI8_1, get_int_b2, get_int_b4, ggml_cuda_dp4a.

// ---- the fork's blocks (ggml/src/ggml-common.h), named apart from Basalt's
struct fk_block_q4_1   { half2 dm; uint8_t qs[16]; };                // QK 32: d, min, nibbles
struct fk_block_q1_0   { half d; uint8_t qs[16]; };                  // QK 128: one scale, sign bits
struct fk_block_pq1_0  { half d; uint8_t qs[8]; };                   // QK 64
struct fk_block_pq2_0  { half d; uint8_t qs[32]; };                  // QK 128: Q2_0's 2-bit codec
struct fk_block_ptq1_0 { uint8_t qs[24]; uint8_t qh[2]; half d; };   // QK 128: base-3 trits
static_assert(sizeof(fk_block_q4_1) == 20 && sizeof(fk_block_q1_0) == 18 && sizeof(fk_block_pq1_0) == 10 &&
              sizeof(fk_block_pq2_0) == 34 && sizeof(fk_block_ptq1_0) == 28, "the fork's block sizes");

// ---- Q4_0 and Q4_1 (vecdotq.cuh, VDR 2)
template <int vdr> __device__ __forceinline__ float fk_vec_dot_q4_0_q8_1_impl(
    const int * v, const int * u, const float & d4, const half2 & ds8) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
        const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi);
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi);
    }
    const float2 ds8f = __half22float2(ds8);
    return d4 * (sumi * ds8f.x - (8*vdr/QI4_0) * ds8f.y);
}

template <int vdr> __device__ __forceinline__ float fk_vec_dot_q4_1_q8_1_impl(
    const int * v, const int * u, const half2 & dm4, const half2 & ds8) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
        const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi);
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi);
    }
    const float2 tmp = __half22float2(__hmul2(dm4, ds8)); // FAST_FP16_AVAILABLE: every architecture Basalt builds
    const float d4d8 = tmp.x;
    const float m4s8 = tmp.y;
    return sumi * d4d8 + m4s8 / (QI8_1 / (vdr * 2));     // QR4_1 = 2
}

__device__ __forceinline__ float fk_vec_dot_q4_0_q8_1(const void * vbq, const block_q8_1 * bq8_1, int kbx, int iqs) {
    const block_q4_0 * bq4_0 = (const block_q4_0 *) vbq + kbx;
    int v[2];
    int u[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        v[i]     = get_int_b2(bq4_0->qs, iqs + i);
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI4_0);
    }
    return fk_vec_dot_q4_0_q8_1_impl<2>(v, u, __half2float(bq4_0->d), bq8_1->ds);
}

__device__ __forceinline__ float fk_vec_dot_q4_1_q8_1(const void * vbq, const block_q8_1 * bq8_1, int kbx, int iqs) {
    const fk_block_q4_1 * bq4_1 = (const fk_block_q4_1 *) vbq + kbx;
    int v[2];
    int u[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        v[i]     = get_int_b4(bq4_1->qs, iqs + i);
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + 4); // QI4_1 = 4
    }
    return fk_vec_dot_q4_1_q8_1_impl<2>(v, u, bq4_1->dm, bq8_1->ds);
}

// ---- Q1_0 and PQ1_0: sign bits, one scale a block (vecdotq.cuh; iqs = the 32-value chunk)
__device__ __forceinline__ float fk_sign_chunk_dot(const int16_t * qs, const block_q8_1 * bq8_1_chunk) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int q  = qs[j];
        const int u0 = get_int_b4(bq8_1_chunk->qs, j*4+0);
        const int u1 = get_int_b4(bq8_1_chunk->qs, j*4+1);
        const int u2 = get_int_b4(bq8_1_chunk->qs, j*4+2);
        const int u3 = get_int_b4(bq8_1_chunk->qs, j*4+3);
        // unpack crumbs into nibble indices
        const int n0 = __byte_perm(0x11100100, 0x11100100, q >> 0); // [0, 1, 4, 5] [ 8,  9, 12, 13]
        const int n1 = __byte_perm(0x11100100, 0x11100100, q >> 2); // [2, 3, 6, 7] [10, 11, 14, 15]
        // unpack nibbles into byte values
        const int s0 = __byte_perm(0x01FF, 0x01FF, n0 >>  0);
        const int s1 = __byte_perm(0x01FF, 0x01FF, n1 >>  0);
        const int s2 = __byte_perm(0x01FF, 0x01FF, n0 >> 16);
        const int s3 = __byte_perm(0x01FF, 0x01FF, n1 >> 16);
        // unshuffle values
        const int v0 = __byte_perm(s0, s1, 0x5410);
        const int v1 = __byte_perm(s0, s1, 0x7632);
        const int v2 = __byte_perm(s2, s3, 0x5410);
        const int v3 = __byte_perm(s2, s3, 0x7632);
        sumi = ggml_cuda_dp4a(v0, u0, sumi);
        sumi = ggml_cuda_dp4a(v1, u1, sumi);
        sumi = ggml_cuda_dp4a(v2, u2, sumi);
        sumi = ggml_cuda_dp4a(v3, u3, sumi);
    }
    return __low2float(bq8_1_chunk->ds) * sumi;
}

__device__ __forceinline__ float fk_vec_dot_q1_0_q8_1(const void * vbq, const block_q8_1 * bq8_1, int kbx, int iqs) {
    const fk_block_q1_0 * b = (const fk_block_q1_0 *) vbq + kbx;
    return __half2float(b->d) * fk_sign_chunk_dot((const int16_t *) b->qs + iqs * 2, bq8_1 + iqs);
}

__device__ __forceinline__ float fk_vec_dot_pq1_0_q8_1(const void * vbq, const block_q8_1 * bq8_1, int kbx, int iqs) {
    const fk_block_pq1_0 * b = (const fk_block_pq1_0 *) vbq + kbx;
    return __half2float(b->d) * fk_sign_chunk_dot((const int16_t *) b->qs + iqs * 2, bq8_1 + iqs);
}

// ---- PQ2_0: Q2_0's 2-bit codec at group 128 (vecdotq.cuh; iqs = the 32-value chunk)
__device__ __forceinline__ float fk_vec_dot_pq2_0_q8_1(const void * vbq, const block_q8_1 * bq8_1, int kbx, int iqs) {
    const fk_block_pq2_0 * bq2_0 = (const fk_block_pq2_0 *) vbq + kbx;
    const float     d2 = __half2float(bq2_0->d);
    const int16_t * qs = (const int16_t *) bq2_0->qs + iqs * 4;
    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q  = qs[j];
        const int u  = get_int_b4(bq8_1_chunk->qs, j*2+0);
        const int v  = get_int_b4(bq8_1_chunk->qs, j*2+1);
        const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
        const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = ggml_cuda_dp4a(u, qx, sumi);
        sumi = ggml_cuda_dp4a(v, qy, sumi);
    }
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d2 * d8 * sumi;
}

// ---- PTQ1_0, ternary (new): a weight is t - 1 for a digit t in {0, 1, 2}, so a chunk's dot is
// d * d8 * (sum t*a - sum a), both sums exact in int32 (dp4a with the digits, dp4a with ones).
// Base-3 digit n of a packed byte (ggml-quants.c: q = byte * 3^n mod 256, digit = (q * 3) >> 8).
__device__ __forceinline__ int fk_trit(uint32_t byte, int n) {
    constexpr uint32_t pow3[5] = { 1, 3, 9, 27, 81 };
    const uint32_t q = (byte * pow3[n]) & 0xFF;
    return (int) ((q * 3) >> 8);
}

// PTQ1_0 (128 values): TQ1_0's base-3 packing at group 128 (vecdotq.cuh's MUSA branch: e = t*16 + m, 80 + t*8 + m,
// 120 + t*2 + h)
__device__ __forceinline__ int fk_digit(const fk_block_ptq1_0 * b, int e) {
    if (e < 80) {
        return fk_trit(b->qs[e % 16], e / 16);
    }
    if (e < 120) {
        return fk_trit(b->qs[16 + (e - 80) % 8], (e - 80) / 8);
    }
    return fk_trit(b->qh[(e - 120) % 2], (e - 120) / 2);
}

template <typename B>
__device__ __forceinline__ float fk_trit_chunk_dot(const B * b, const block_q8_1 * bq8_1, int iqs) {
    const block_q8_1 * y = bq8_1 + iqs;
    int sumi = 0, suma = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e0 = iqs*32 + 4*i;
        const int t  = fk_digit(b, e0) | (fk_digit(b, e0 + 1) << 8) | (fk_digit(b, e0 + 2) << 16) |
                       (fk_digit(b, e0 + 3) << 24);
        const int u  = get_int_b4(y->qs, i);
        sumi = ggml_cuda_dp4a(t, u, sumi);
        suma = ggml_cuda_dp4a(0x01010101, u, suma);
    }
    return __half2float(b->d) * __low2float(y->ds) * (float) (sumi - suma);
}

__device__ __forceinline__ float fk_vec_dot_ptq1_0_q8_1(const void * vbq, const block_q8_1 * bq8_1, int kbx, int iqs) {
    return fk_trit_chunk_dot((const fk_block_ptq1_0 *) vbq + kbx, bq8_1, iqs);
}

// ---- the formats, by ggml type id (qk values a block, ipb dot calls a block, step the part stride)
template<> struct Fmt<2> { static constexpr int qk = 32, ipb = 2, step = 2;       // Q4_0
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return fk_vec_dot_q4_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<3> { static constexpr int qk = 32, ipb = 2, step = 2;       // Q4_1
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return fk_vec_dot_q4_1_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<41> { static constexpr int qk = 128, ipb = 4, step = 1;     // Q1_0
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return fk_vec_dot_q1_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<144> { static constexpr int qk = 64, ipb = 2, step = 1;     // PQ1_0
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return fk_vec_dot_pq1_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<142> { static constexpr int qk = 128, ipb = 4, step = 1;    // PQ2_0
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return fk_vec_dot_pq2_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<143> { static constexpr int qk = 128, ipb = 4, step = 1;    // PTQ1_0
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return fk_vec_dot_ptq1_0_q8_1(v, y, kbx, iqs); } };

// the fork's formats in each role (appended to iq_kernels.cu's GU_FMTS and D_FMTS). The gate/up list also takes two of
// Basalt's own formats that Basalt compiles only for the down matrix, IQ4_NL (20) and Q5_1 (7): their Fmt is Basalt's,
// unchanged; only the gate/up kernels are instantiated for them here.
#define FORK_TYPES(X)   X(2) X(3) X(41) X(144) X(142) X(143)
#define FORK_GU_FMTS(X) FORK_TYPES(X) X(20) X(7)
#define FORK_D_FMTS(X)  FORK_TYPES(X)

inline bool fork_fmt(int t) {
    switch (t) {
#define FK_CASE(T) case T:
        FORK_TYPES(FK_CASE)
#undef FK_CASE
            return true;
        default:
            return false;
    }
}

inline size_t fork_fmt_row_bytes(int t, int64_t n) {
    switch (t) {
        case 2:   return (size_t) (n / 32) * sizeof(block_q4_0);
        case 3:   return (size_t) (n / 32) * sizeof(fk_block_q4_1);
        case 41:  return (size_t) (n / 128) * sizeof(fk_block_q1_0);
        case 144: return (size_t) (n / 64) * sizeof(fk_block_pq1_0);
        case 142: return (size_t) (n / 128) * sizeof(fk_block_pq2_0);
        case 143: return (size_t) (n / 128) * sizeof(fk_block_ptq1_0);
        default:  return 0;
    }
}

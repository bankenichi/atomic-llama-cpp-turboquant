#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"

#if !defined(GGML_USE_MUSA)

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < ne30) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) selected);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + ggml_cuda_popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & ((ggml_cuda_thread_mask_t)1 << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += ggml_cuda_popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :
                                             flash_attn_mask_to_sparse_indices<8, false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_MUSA)
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f) {
        return false;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // a pass of the exact-KV-tail op (ggml_cuda_fattn_parts) needs at least two KV blocks per tile: the gathered
    // length (at least n_kv_max) must exceed nbatch_fa, which is at most 256 in every MMA configuration
    if (ggml_cuda_fattn_parts_request != nullptr && n_kv_max <= 256) {
        return false;
    }

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * V = dst->src[2];

    // keep type_K/type_V: the F16 instantiation converts K/V to f16 into scratch that
    // ggml_cuda_flash_attn_ext_get_alloc_size does not reserve for the in-place quantized path
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) > GGML_CUDA_CC_TURING && ggml_is_quantized(V->type) && Q->ne[1] > 2 && Q->ne[1] <= 4) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

#if !defined(GGML_USE_MUSA)
    if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16 && ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        int ncols2 = 1;
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
        return ncols2;
    }

    // Personal fork: gqa_ratio 6 (e.g. 24 Q heads on 4 KV heads): with ncols2 = 8 two of the eight head slots of every
    // MMA tile are padding (25 % of the MMA work). For many query tokens (prompt processing) that waste outweighs the
    // repeated K/V loads of ncols2 = 2; for few tokens (decode, MTP verify) it does not.
    if (gqa_ratio == 6 && Q->ne[1] >= 64) {
        return 2;
    }

    int ncols2 = 1;
    while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
        ncols2 *= 2;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    switch (ncols2) {
        case 8:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
            break;
        case 4:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
            break;
        case 2:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
            break;
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            if (ggml_cuda_fattn_mma_kv_native_supported(dst)) {
                // Prism's in-place quantized K/V variants (no F16 copy of the cache), type_K == type_V
                if (K->type == GGML_TYPE_Q4_0) {
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst);
                } else {
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
                }
                break;
            }
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            if (ggml_cuda_fattn_mma_kv_native_supported(dst)) {
                // Prism's in-place quantized K/V variants (no F16 copy of the cache), type_K == type_V
                if (K->type == GGML_TYPE_Q4_0) {
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst);
                } else {
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
                }
                break;
            }
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

// Same as FATTN_VEC_CASE but without the GGML_CUDA_FA_<K>_<V> guard, for the
// fork-private K/V pairs whose instances are compiled unconditionally.
#define FATTN_VEC_CASE_ALWAYS(D, type_K_case, type_V_case)                                                                         {                                                                                                                                  const bool type_K_okay = type_K == GGML_TYPE_##type_K_case || (type_K == GGML_TYPE_F32 && GGML_TYPE_##type_K_case == GGML_TYPE_F16);         const bool type_V_okay = type_V == GGML_TYPE_##type_V_case || (type_V == GGML_TYPE_F32 && GGML_TYPE_##type_V_case == GGML_TYPE_F16);         if (head_size == (D) && type_K_okay && type_V_okay) {                                                                              return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                             }                                                                                                                          }                                                                                                                          
#define FATTN_VEC_CASES_ALL_D_ALWAYS(type_K_case, type_V_case)     FATTN_VEC_CASE_ALWAYS( 64, type_K_case, type_V_case)           FATTN_VEC_CASE_ALWAYS(128, type_K_case, type_V_case)           FATTN_VEC_CASE_ALWAYS(256, type_K_case, type_V_case)       
typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    // Personal-fork TurboQuant KV pairs. Their template instances are always
    // compiled by ggml_cuda_fattn_vec_instances() (ggml/cmake/common.cmake),
    // so they bypass the GGML_CUDA_FA_<K>_<V> selection macros, which only
    // exist for upstream types. The mixed pairs serve the layer-adaptive cache
    // policy and asymmetric K/V configurations; without them those caches
    // would silently fall back to the slow f16 conversion path.
    FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO3_0, TURBO3_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO3_0, Q8_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(Q8_0,     TURBO3_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(F16,      TURBO3_0)

    FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO2_0, TURBO2_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO2_0, Q8_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(Q8_0,     TURBO2_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(F16,      TURBO2_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO3_0, TURBO2_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO2_0, TURBO3_0)

    FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO4_0, TURBO4_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(Q8_0,     TURBO4_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(F16,      TURBO4_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO4_0, TURBO3_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO3_0, TURBO4_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO4_0, TURBO2_0)
    FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO2_0, TURBO4_0)
    FATTN_VEC_CASES_ALL_D(PQ2_0M, F16)
    FATTN_VEC_CASES_ALL_D(PQ2_0M, BF16)
    FATTN_VEC_CASES_ALL_D(PQ2_0M, Q4_0)
    FATTN_VEC_CASES_ALL_D(PQ2_0M, Q4_1)
    FATTN_VEC_CASES_ALL_D(PQ2_0M, Q5_0)
    FATTN_VEC_CASES_ALL_D(PQ2_0M, Q5_1)
    FATTN_VEC_CASES_ALL_D(PQ2_0M, Q8_0)
    FATTN_VEC_CASES_ALL_D(PQ2_0M, PQ2_0M)
    FATTN_VEC_CASES_ALL_D(F16,  PQ2_0M)
    FATTN_VEC_CASES_ALL_D(BF16, PQ2_0M)
    FATTN_VEC_CASES_ALL_D(Q4_0, PQ2_0M)
    FATTN_VEC_CASES_ALL_D(Q4_1, PQ2_0M)
    FATTN_VEC_CASES_ALL_D(Q5_0, PQ2_0M)
    FATTN_VEC_CASES_ALL_D(Q5_1, PQ2_0M)
    FATTN_VEC_CASES_ALL_D(Q8_0, PQ2_0M)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_TURBO2_0:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_PQ2_0M:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
        case 640:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // a K/V row must be whole blocks of its type (PQ2_0 / PQ2_0M blocks are 128 wide, D = 64 is half a block)
    if (K->ne[0] % ggml_blck_size(K->type) != 0 || V->ne[0] % ggml_blck_size(V->type) != 0) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // the tile and vec kernels implement the indexed bias, the mma kernel does not
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // The modern MMA implementation cannot instantiate the narrow-column variants required by
    // TurboQuant's padded 576 -> 640 K rows. A dedicated 640x512 TILE kernel is compiled instead.
    if (Q->ne[0] == 640) {
        return BEST_FATTN_KERNEL_TILE;
    }

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            // batch-invariant mode: the same (vector) kernel for 1 to 8 queries, so a token verified in a
            // speculative batch attends with the same arithmetic as a token decoded alone
            if (ggml_cuda_batch_invariant() && Q->ne[1] <= 8 && Q->ne[3] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4
                const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                    ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                    ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
                // Preserve short-context decode arithmetic for Prism packed models.
                // Routing 256-wide GQA heads to MMA changes their logits.
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && K->ne[1] >= 8192)) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    // Above GQA 4 the MMA kernel is faster on Ada (same rule as for F16 K/V above), but only when it reads K/V in place.
                    // Otherwise it converts the whole cache to f16 on every call, so keep the vector kernel.
                    if (Q->ne[1] <= 2 && (gqa_ratio <= 4 || !ggml_cuda_fattn_mma_kv_native_supported(dst))) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

static size_t ggml_cuda_fattn_tail_alloc_size(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    // with an exact tail: the two passes' own scratch and their partial results (ggml_cuda_flash_attn_ext_tail)
    if (ggml_flash_attn_ext_has_tail(dst)) {
        return ggml_cuda_fattn_tail_alloc_size(device, dst);
    }

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_MMA_F16:
            if (ggml_cuda_fattn_mma_kv_native_supported(dst) || ggml_cuda_fattn_prefill_f16(dst)) {
                // In-place quantized K/V kernel, or f16 copies taken from the pool: nothing to reserve beyond dst.
                break;
            }
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_TILE:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

// Head size 72 (e.g. vision encoders) has no MMA kernel: the MMA tiles need DKQ to be a multiple of 16. For prefill-sized
// batches, zero-pad Q/K/V from 72 to 80 in pool memory, run the D=80 MMA kernel and drop the padding from the output.
// The zero columns add nothing to KQ and the padded output columns are discarded. GGML_CUDA_FA_PAD72=0 disables it.
static constexpr int FATTN_PAD72_D = 80;

static ggml_tensor ggml_cuda_fattn_pad72_desc(const ggml_tensor * src, const ggml_type type, void * data) {
    ggml_tensor t = *src;
    t.type      = type;
    t.ne[0]     = FATTN_PAD72_D;
    t.nb[0]     = ggml_type_size(type);
    t.nb[1]     = t.nb[0]*t.ne[0];
    t.nb[2]     = t.nb[1]*t.ne[1];
    t.nb[3]     = t.nb[2]*t.ne[2];
    t.data      = data;
    t.view_src  = nullptr;
    t.view_offs = 0;
    return t;
}

// only pad when the padded problem would run on the MMA kernel (mask, sinks, ALiBi and GQA rules unchanged)
static bool ggml_cuda_fattn_pad72_selects_mma(const int device, const ggml_tensor * dst) {
    ggml_tensor Qp = ggml_cuda_fattn_pad72_desc(dst->src[0], GGML_TYPE_F32, nullptr);
    ggml_tensor Kp = ggml_cuda_fattn_pad72_desc(dst->src[1], GGML_TYPE_F16, nullptr);
    ggml_tensor Vp = ggml_cuda_fattn_pad72_desc(dst->src[2], GGML_TYPE_F16, nullptr);
    ggml_tensor Op = ggml_cuda_fattn_pad72_desc(dst, dst->type, nullptr);
    Op.src[0] = &Qp; Op.src[1] = &Kp; Op.src[2] = &Vp;
    return ggml_cuda_get_best_fattn_kernel(device, &Op) == BEST_FATTN_KERNEL_MMA_F16;
}

static bool ggml_cuda_fattn_pad72_applies(const int device, const int cc, const ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_FA_PAD72");
        return e == nullptr || atoi(e) != 0;
    }();
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    float logit_softcap;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    // the MMA launcher takes the Q strides and the K/V nb1/nb2 as int32, and padding grows them by 80/72
    const bool strides_fit =
        (int64_t) FATTN_PAD72_D*sizeof(float)*Q->ne[1]*Q->ne[2] <= INT_MAX &&
        (int64_t) FATTN_PAD72_D*sizeof(half)*K->ne[1] <= INT_MAX &&
        (int64_t) FATTN_PAD72_D*sizeof(half)*V->ne[1] <= INT_MAX;
    // softcap is only implemented for head sizes 128/256/512, so leave it on its current path
    return enabled && turing_mma_available(cc) &&
        Q->ne[0] == 72 && K->ne[0] == 72 && V->ne[0] == 72 && Q->ne[1] > 8 &&
        logit_softcap == 0.0f && strides_fit &&
        (K->type == GGML_TYPE_F16 || K->type == GGML_TYPE_F32) &&
        (V->type == GGML_TYPE_F16 || V->type == GGML_TYPE_F32) &&
        ggml_cuda_fattn_pad72_selects_mma(device, dst);
}

// one block per row of src, zero-filling the columns [ne0_src, ne0_dst) of the contiguous dst row
template <typename src_t, typename dst_t>
static __global__ void k_fattn_pad_rows(const char * __restrict__ src, dst_t * __restrict__ dst, const int ne0_src, const int ne0_dst,
        const int64_t ne1, const int64_t ne2, const size_t nb1, const size_t nb2, const size_t nb3) {
    const int64_t row = blockIdx.x;
    const int64_t i1  = row % ne1;
    const int64_t i2  = (row / ne1) % ne2;
    const int64_t i3  = row / (ne1*ne2);
    const src_t * src_row = (const src_t *) (src + i1*nb1 + i2*nb2 + i3*nb3);
    for (int i0 = threadIdx.x; i0 < ne0_dst; i0 += blockDim.x) {
        const float v = i0 < ne0_src ? ggml_cuda_cast<float>(src_row[i0]) : 0.0f;
        dst[row*ne0_dst + i0] = ggml_cuda_cast<dst_t>(v);
    }
}

// copy the first ne0_dst columns of each contiguous src row into the (possibly strided) dst
static __global__ void k_fattn_unpad_rows(const float * __restrict__ src, char * __restrict__ dst, const int ne0_src, const int ne0_dst,
        const int64_t ne1, const int64_t ne2, const size_t nb1, const size_t nb2, const size_t nb3) {
    const int64_t row = blockIdx.x;
    const int64_t i1  = row % ne1;
    const int64_t i2  = (row / ne1) % ne2;
    const int64_t i3  = row / (ne1*ne2);
    float * dst_row = (float *) (dst + i1*nb1 + i2*nb2 + i3*nb3);
    for (int i0 = threadIdx.x; i0 < ne0_dst; i0 += blockDim.x) {
        dst_row[i0] = src[row*ne0_src + i0];
    }
}

template <typename dst_t>
static void ggml_cuda_fattn_pad_tensor(const ggml_tensor * src, dst_t * dst, ggml_tensor & padded, const ggml_type padded_type, cudaStream_t stream) {
    GGML_ASSERT(src->nb[0] == ggml_element_size(src));
    const int64_t nrows = src->ne[1]*src->ne[2]*src->ne[3];
    GGML_ASSERT(nrows <= INT_MAX);
    if (src->type == GGML_TYPE_F32) {
        k_fattn_pad_rows<float, dst_t><<<nrows, 128, 0, stream>>>((const char *) src->data, dst, src->ne[0], FATTN_PAD72_D,
            src->ne[1], src->ne[2], src->nb[1], src->nb[2], src->nb[3]);
    } else {
        GGML_ASSERT(src->type == GGML_TYPE_F16);
        k_fattn_pad_rows<half, dst_t><<<nrows, 128, 0, stream>>>((const char *) src->data, dst, src->ne[0], FATTN_PAD72_D,
            src->ne[1], src->ne[2], src->nb[1], src->nb[2], src->nb[3]);
    }
    padded = ggml_cuda_fattn_pad72_desc(src, padded_type, dst);
}

static void ggml_cuda_flash_attn_ext_pad72(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<float> Q_p(ctx.pool(), FATTN_PAD72_D*Q->ne[1]*Q->ne[2]*Q->ne[3]);
    ggml_cuda_pool_alloc<half>  K_p(ctx.pool(), FATTN_PAD72_D*K->ne[1]*K->ne[2]*K->ne[3]);
    ggml_cuda_pool_alloc<half>  V_p(ctx.pool(), FATTN_PAD72_D*V->ne[1]*V->ne[2]*V->ne[3]);
    ggml_cuda_pool_alloc<float> O_p(ctx.pool(), FATTN_PAD72_D*dst->ne[1]*dst->ne[2]*dst->ne[3]);

    ggml_tensor Qp, Kp, Vp;
    ggml_cuda_fattn_pad_tensor(Q, Q_p.get(), Qp, GGML_TYPE_F32, stream);
    ggml_cuda_fattn_pad_tensor(K, K_p.get(), Kp, GGML_TYPE_F16, stream);
    ggml_cuda_fattn_pad_tensor(V, V_p.get(), Vp, GGML_TYPE_F16, stream);

    ggml_tensor Op = ggml_cuda_fattn_pad72_desc(dst, dst->type, O_p.get());
    Op.src[0] = &Qp;
    Op.src[1] = &Kp;
    Op.src[2] = &Vp;

    ggml_cuda_flash_attn_ext_mma_f16(ctx, &Op);

    const int64_t nrows = dst->ne[1]*dst->ne[2]*dst->ne[3];
    k_fattn_unpad_rows<<<nrows, 128, 0, stream>>>(O_p.get(), (char *) dst->data, FATTN_PAD72_D, dst->ne[0],
        dst->ne[1], dst->ne[2], dst->nb[1], dst->nb[2], dst->nb[3]);
    CUDA_CHECK(cudaGetLastError());
}

//
// Exact KV tail (ggml_flash_attn_ext_add_tail, docs/development/kv-exact-tail.md)
//
// The op attends over the rows of K/V (the quantized cache) and the F16 rows of K_tail/V_tail in one softmax; the
// mask has n_kv + n_tail columns. It runs as two FlashAttention passes, each with the kernel the selector picks for
// that pass alone:
// - the body: K/V with mask columns [0, n_kv) and the sinks, i.e. exactly the plain op's kernel and arithmetic
//   (including the in-place quantized MMA kernel and the vector kernel's quantized dot products);
// - the tail: K_tail/V_tail with mask columns [n_kv, n_kv + n_tail) and no sinks (they count once, with the body).
// Both leave unnormalised partial results with their (max, sum) (ggml_cuda_fattn_parts: parallel blocks for the
// vector and tile kernels, at least two stream-k blocks per tile merged per row for the MMA kernel), and
// flash_attn_combine_two merges them into dst. No pass converts the quantized rows beyond what the plain op does.
// The partial results live behind dst in the compute buffer (ggml_cuda_flash_attn_ext_get_alloc_size).

thread_local ggml_cuda_fattn_parts * ggml_cuda_fattn_parts_request = nullptr;

// merge of two sets of partial results (layout as for flash_attn_combine_results) into the final rows; parts_a may
// be dst itself when it holds one entry per row (each thread reads its element before writing it)
template <int D>
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_two(
        const float  * parts_a, const float2 * __restrict__ meta_a, const int blocks_a,
        const float  * __restrict__ parts_b, const float2 * __restrict__ meta_b, const int blocks_b,
        float * dst) {
    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j = (sequence*ne01 + col)*ne02 + head;

    parts_a += j*blocks_a*D;
    meta_a  += j*blocks_a;
    parts_b += j*blocks_b*D;
    meta_b  += j*blocks_b;
    dst     += j*D;

    const int tid = threadIdx.x;

    float kqmax = -FLT_MAX;
    for (int l = 0; l < blocks_a; ++l) {
        kqmax = fmaxf(kqmax, meta_a[l].x);
    }
    for (int l = 0; l < blocks_b; ++l) {
        kqmax = fmaxf(kqmax, meta_b[l].x);
    }

    float num = 0.0f;
    float den = 0.0f;
    for (int l = 0; l < blocks_a; ++l) {
        const float s = expf(meta_a[l].x - kqmax);
        num += s*parts_a[l*D + tid];
        den += s*meta_a[l].y;
    }
    for (int l = 0; l < blocks_b; ++l) {
        const float s = expf(meta_b[l].x - kqmax);
        num += s*parts_b[l*D + tid];
        den += s*meta_b[l].y;
    }

    dst[tid] = num/den;
}

// mask columns [c0, c0 + n) as a view
static ggml_tensor ggml_cuda_fattn_tail_mask_view(const ggml_tensor * mask, const int64_t c0, const int64_t n) {
    ggml_tensor m = *mask;
    m.ne[0]     = n;
    m.data      = (char *) mask->data + c0*mask->nb[0];
    m.view_src  = nullptr;
    m.view_offs = 0;
    return m;
}

// the op without its tail, attending over K/V with the first n_kv mask columns
static ggml_tensor ggml_cuda_fattn_tail_body_op(const ggml_tensor * dst, ggml_tensor & mask_body) {
    mask_body = ggml_cuda_fattn_tail_mask_view(dst->src[3], 0, dst->src[1]->ne[1]);
    ggml_tensor op = *dst;
    op.src[3] = &mask_body;
    op.src[GGML_FLASH_ATTN_EXT_SRC_K_TAIL] = nullptr;
    op.src[GGML_FLASH_ATTN_EXT_SRC_V_TAIL] = nullptr;
    return op;
}

// the op over the tail rows alone: mask columns [n_kv, n_kv + n_tail), no sinks
static ggml_tensor ggml_cuda_fattn_tail_tail_op(const ggml_tensor * dst, ggml_tensor & mask_tail) {
    const ggml_tensor * K_tail = ggml_flash_attn_ext_k_tail(dst);
    const ggml_tensor * V_tail = ggml_flash_attn_ext_v_tail(dst);
    mask_tail = ggml_cuda_fattn_tail_mask_view(dst->src[3], dst->src[1]->ne[1], K_tail->ne[1]);
    ggml_tensor op = *dst;
    op.src[1] = const_cast<ggml_tensor *>(K_tail);
    op.src[2] = const_cast<ggml_tensor *>(V_tail);
    op.src[3] = &mask_tail;
    op.src[4] = nullptr;
    op.src[GGML_FLASH_ATTN_EXT_SRC_K_TAIL] = nullptr;
    op.src[GGML_FLASH_ATTN_EXT_SRC_V_TAIL] = nullptr;
    return op;
}

// bytes of partial results (and their (max, sum)) one pass with parallel blocks (vector and tile kernels) keeps per
// call: 16 MiB for both passes together
static constexpr int64_t FATTN_TAIL_PARTS_BUDGET = int64_t(8) << 20;

// partial-result entries per row reserved for one pass: one for the MMA kernel (its blocks are merged per row), else
// as many parallel blocks as fill the GPU for few rows (decode), within FATTN_TAIL_PARTS_BUDGET (one block per row
// for prompt-sized batches); launch_fattn never uses more than this
static int ggml_cuda_fattn_tail_max_blocks(const int device, const ggml_tensor * op) {
    if (ggml_cuda_get_best_fattn_kernel(device, op) == BEST_FATTN_KERNEL_MMA_F16) {
        return 1;
    }
    const ggml_tensor * Q = op->src[0];
    int64_t nrows = ggml_nrows(op);
    // batch-invariant mode: the same bound for 1 to 8 queries (the vector kernel's range there), so a query's partial
    // results are split and merged alike whatever the batch size
    if (ggml_cuda_batch_invariant() && Q->ne[1] <= 8) {
        nrows = nrows/Q->ne[1]*8;
    }
    const int64_t DV     = op->src[2]->ne[0];
    const int64_t n_kv   = op->src[1]->ne[1];
    const int64_t by_mem = std::max<int64_t>(1, FATTN_TAIL_PARTS_BUDGET/std::max<int64_t>(1, nrows*(DV*int64_t(sizeof(float)) + int64_t(sizeof(float2)))));
    const int64_t by_kv  = std::max<int64_t>(1, n_kv/32); // no kernel takes fewer than 32 KV rows per block
    return (int) std::min<int64_t>(std::min<int64_t>(by_mem, by_kv), 1024);
}

static int64_t ggml_cuda_fattn_tail_next_pow2(const int64_t x) {
    int64_t p = 1;
    while (p < x) {
        p *= 2;
    }
    return p;
}

// float2 entries of stream-k scratch an MMA pass with partial results may need (launch_fattn, stream_k && parts):
// ntiles_dst*P blocks of ncols*(2 + DV/2) each. P = 2 has to fit for every column choice of the MMA kernel (ncols2 up
// to 8 and to the GQA ratio's next power of 2, ncols1 = ncols/ncols2 for ncols 8..64); more blocks per tile, up to
// filling the GPU at the configuration's occupancy for the columns the kernel takes for this many queries, only make
// the pass faster (launch_fattn stays within what is reserved)
static size_t ggml_cuda_fattn_tail_fixup_size(const int device, const ggml_tensor * op) {
    const ggml_tensor * Q = op->src[0];
    const ggml_tensor * K = op->src[1];
    const ggml_tensor * V = op->src[2];

    const int cc  = ggml_cuda_info().devices[device].cc;
    const int nsm = ggml_cuda_info().devices[device].nsm;

    const int     DKQ  = (int) Q->ne[0];
    const int     DV   = (int) V->ne[0];
    const int64_t gqa  = Q->ne[2]/K->ne[2];
    const int64_t ne01 = Q->ne[1];

    size_t cols_two  = 0; // two blocks per tile
    size_t cols_fill = 0; // the GPU filled
    for (int64_t ncols2 = 1; ncols2 <= 8 && ncols2 <= ggml_cuda_fattn_tail_next_pow2(gqa); ncols2 *= 2) {
        for (int64_t ncols = 8; ncols <= 64; ncols *= 2) {
            const int64_t ncols1 = ncols/ncols2;
            if (ncols1 < 1) {
                continue;
            }
            const fattn_mma_config cfg = ggml_cuda_fattn_mma_get_config(DKQ, DV, (int) ncols, cc);
            if (cfg.nbatch_fa == 0) {
                continue;
            }
            const int64_t ntiles_dst = (ne01 + ncols1 - 1)/ncols1 * ((gqa + ncols2 - 1)/ncols2) * K->ne[2] * Q->ne[3];
            cols_two = std::max<size_t>(cols_two, size_t(2*ntiles_dst*ncols));
            if (ncols1 <= std::max<int64_t>(16/ncols2, ggml_cuda_fattn_tail_next_pow2(ne01))) {
                cols_fill = std::max<size_t>(cols_fill, size_t(nsm)*cfg.occupancy*ncols);
            }
        }
    }
    return std::max(cols_two, cols_fill) * size_t(2 + DV/2);
}

// the largest KV block of the MMA configurations a pass with this head size may use (nbatch_fa)
static int ggml_cuda_fattn_tail_mma_nbatch_fa_max(const int device, const ggml_tensor * op) {
    const int cc  = ggml_cuda_info().devices[device].cc;
    const int DKQ = (int) op->src[0]->ne[0];
    const int DV  = (int) op->src[2]->ne[0];
    int nbatch_fa = 0;
    for (int ncols = 8; ncols <= 64; ncols *= 2) {
        nbatch_fa = std::max(nbatch_fa, ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nbatch_fa);
    }
    return nbatch_fa;
}

// where the passes leave their partial results, as byte offsets from dst->data
struct ggml_cuda_fattn_tail_layout {
    int    blocks_a; // entries per row of the body pass
    int    blocks_b; // entries per row of the tail pass
    bool   a_in_dst; // the body pass (MMA kernel, one entry per row) writes into dst itself
    size_t parts_a;
    size_t meta_a;
    size_t parts_b;
    size_t meta_b;
    size_t fixup;      // stream-k scratch of the MMA passes (shared: the passes run one after the other)
    size_t fixup_size; // in float2
    size_t end;        // total allocation of dst
};

static ggml_cuda_fattn_tail_layout ggml_cuda_fattn_tail_get_layout(const int device, const ggml_tensor * dst) {
    ggml_tensor mask_body;
    ggml_tensor mask_tail;
    const ggml_tensor body = ggml_cuda_fattn_tail_body_op(dst, mask_body);
    const ggml_tensor tail = ggml_cuda_fattn_tail_tail_op(dst, mask_tail);

    const size_t nrows = ggml_nrows(dst);
    const size_t DV    = dst->src[2]->ne[0];

    const bool mma_a = ggml_cuda_get_best_fattn_kernel(device, &body) == BEST_FATTN_KERNEL_MMA_F16;
    const bool mma_b = ggml_cuda_get_best_fattn_kernel(device, &tail) == BEST_FATTN_KERNEL_MMA_F16;

    ggml_cuda_fattn_tail_layout l = {};
    l.blocks_a = ggml_cuda_fattn_tail_max_blocks(device, &body);
    l.blocks_b = ggml_cuda_fattn_tail_max_blocks(device, &tail);
    l.a_in_dst = mma_a;

    // first what the passes' kernels keep behind dst themselves (F16 copies of K/V where a kernel needs them); the
    // passes run one after the other and share that space
    size_t off = std::max(ggml_cuda_flash_attn_ext_get_alloc_size(device, &body), ggml_cuda_flash_attn_ext_get_alloc_size(device, &tail));
    auto take = [&off](const size_t n) {
        off = GGML_PAD(off, 128);
        const size_t at = off;
        off += n;
        return at;
    };
    const size_t parts_begin = GGML_PAD(off, 128);
    l.parts_a = l.a_in_dst ? 0 : take(nrows*l.blocks_a*DV*sizeof(float));
    l.meta_a  = take(nrows*l.blocks_a*sizeof(float2));
    l.parts_b = take(nrows*l.blocks_b*DV*sizeof(float));
    l.meta_b  = take(nrows*l.blocks_b*sizeof(float2));
    // for every batch small enough to stay within the budget the same size (decode, 2-8 queries of speculative
    // verification: whatever the selector picks), so no such graph needs more than the reserved decode graph
    off = std::max(off, parts_begin + 2*size_t(FATTN_TAIL_PARTS_BUDGET) + 4*128);
    l.fixup_size = std::max(mma_a ? ggml_cuda_fattn_tail_fixup_size(device, &body) : 0,
                            mma_b ? ggml_cuda_fattn_tail_fixup_size(device, &tail) : 0);
    l.fixup   = take(l.fixup_size*sizeof(float2));
    l.end     = off;
    return l;
}

static size_t ggml_cuda_fattn_tail_alloc_size(int device, const ggml_tensor * dst) {
    return ggml_cuda_fattn_tail_get_layout(device, dst).end;
}

static void ggml_cuda_flash_attn_ext_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// one pass with its partial results going to req
static void ggml_cuda_fattn_tail_pass(ggml_backend_cuda_context & ctx, ggml_tensor * op, ggml_cuda_fattn_parts & req) {
    GGML_ASSERT(ggml_cuda_fattn_parts_request == nullptr);
    ggml_cuda_fattn_parts_request = &req;
    ggml_cuda_flash_attn_ext_dispatch(ctx, op);
    ggml_cuda_fattn_parts_request = nullptr;
    GGML_ASSERT(req.used_blocks >= 1 && req.used_blocks <= req.max_blocks);
}

static void ggml_cuda_flash_attn_ext_tail(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(dst->src[3] != nullptr && dst->src[5] == nullptr);
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int device = ggml_cuda_get_device();
    const ggml_cuda_fattn_tail_layout l = ggml_cuda_fattn_tail_get_layout(device, dst);

    char * base = (char *) dst->data;
    float2 * fixup = l.fixup_size > 0 ? (float2 *) (base + l.fixup) : nullptr;
    ggml_cuda_fattn_parts req_a = { l.a_in_dst ? (float *) base : (float *) (base + l.parts_a), (float2 *) (base + l.meta_a), l.blocks_a, 0, fixup, l.fixup_size };
    ggml_cuda_fattn_parts req_b = { (float *) (base + l.parts_b), (float2 *) (base + l.meta_b), l.blocks_b, 0, fixup, l.fixup_size };

    ggml_tensor mask_body;
    ggml_tensor mask_tail;
    ggml_tensor body = ggml_cuda_fattn_tail_body_op(dst, mask_body);
    ggml_tensor tail = ggml_cuda_fattn_tail_tail_op(dst, mask_tail);

    ggml_cuda_fattn_tail_pass(ctx, &body, req_a);
    ggml_cuda_fattn_tail_pass(ctx, &tail, req_b);

    const int64_t DV = V->ne[0];
    const dim3 block_dim(DV, 1, 1);
    const dim3 blocks_num(Q->ne[1], Q->ne[2], Q->ne[3]);
    cudaStream_t stream = ctx.stream();
    switch (DV) {
        case  64: flash_attn_combine_two< 64><<<blocks_num, block_dim, 0, stream>>>(req_a.parts, req_a.meta, req_a.used_blocks, req_b.parts, req_b.meta, req_b.used_blocks, (float *) dst->data); break;
        case 128: flash_attn_combine_two<128><<<blocks_num, block_dim, 0, stream>>>(req_a.parts, req_a.meta, req_a.used_blocks, req_b.parts, req_b.meta, req_b.used_blocks, (float *) dst->data); break;
        case 256: flash_attn_combine_two<256><<<blocks_num, block_dim, 0, stream>>>(req_a.parts, req_a.meta, req_a.used_blocks, req_b.parts, req_b.meta, req_b.used_blocks, (float *) dst->data); break;
        default: GGML_ABORT("FlashAttention tail: no combine kernel for DV = %d", (int) DV);
    }
    CUDA_CHECK(cudaGetLastError());
}

// a tail is supported if both passes are: F16 tail rows, KV lengths with the kernels' stride (at least two KV blocks
// for the MMA kernel), K and V widths the combine kernel has
static bool ggml_cuda_flash_attn_ext_tail_supported(const int device, const ggml_tensor * dst) {
    const ggml_tensor * K      = dst->src[1];
    const ggml_tensor * V      = dst->src[2];
    const ggml_tensor * mask   = dst->src[3];
    const ggml_tensor * K_tail = ggml_flash_attn_ext_k_tail(dst);
    const ggml_tensor * V_tail = ggml_flash_attn_ext_v_tail(dst);

    // the tail is never combined with kv_rows (src[5]) or a bias (src[6], src[7]), see ggml_flash_attn_ext_add_tail
    if (!mask || dst->src[5] != nullptr || ggml_flash_attn_ext_has_bias(dst) || !K_tail || !V_tail) {
        return false;
    }
    if (K_tail->type != GGML_TYPE_F16 || V_tail->type != GGML_TYPE_F16) {
        return false;
    }
    if (K->ne[1] == 0 || K->ne[1] % FATTN_KQ_STRIDE != 0 || K_tail->ne[1] == 0 || K_tail->ne[1] % FATTN_KQ_STRIDE != 0 ||
            mask->ne[0] < K->ne[1] + K_tail->ne[1]) {
        return false;
    }
    if (V->view_src && (V->view_src == K || V->view_src == K->view_src)) {
        return false; // MLA: V is a view of K
    }
    if (K->ne[0] != V->ne[0] || (V->ne[0] != 64 && V->ne[0] != 128 && V->ne[0] != 256)) {
        return false; // combine kernel instances; MMA KV blocks of at most 128 rows for these widths
    }

    ggml_tensor mask_body;
    ggml_tensor mask_tail;
    const ggml_tensor body = ggml_cuda_fattn_tail_body_op(dst, mask_body);
    const ggml_tensor tail = ggml_cuda_fattn_tail_tail_op(dst, mask_tail);
    for (const ggml_tensor * pass : { &body, &tail }) {
        const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, pass);
        if (kernel == BEST_FATTN_KERNEL_NONE) {
            return false;
        }
        // an MMA pass leaves partial results through stream-k with at least two blocks per output tile, so its KV
        // length must span at least two KV blocks (launch_fattn); refused here rather than failing there. Not reached
        // on NVIDIA today and so not covered by any test (every KV length is a multiple of 256, the largest nbatch_fa
        // of these widths 128): a guard for MMA configurations with larger KV blocks, to be tested when one is added
        if (kernel == BEST_FATTN_KERNEL_MMA_F16 && pass->src[1]->ne[1] <= ggml_cuda_fattn_tail_mma_nbatch_fa_max(device, pass)) {
            return false;
        }
    }
    return true;
}

// fork (round L piece 4, Basalt's QSA form): with kv_rows every query token is its own slice (Q->ne[3]), and the
// kernels put the slices times the heads in a grid dimension of at most 65,535 blocks (the vec kernel's z, the mask
// scan's y): a 4,096-token prompt ubatch with 16 heads is 65,536 ("invalid argument" at launch). Such a call runs in
// runs of slices; a slice reads only its own Q rows, mask row and list and writes only its own output, so the runs
// give the result of one call
static bool ggml_cuda_flash_attn_ext_rows_sliced(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];
    const int64_t n   = Q->ne[3];
    const int64_t per = 65535 / std::max<int64_t>(1, Q->ne[2]);
    if (rows == nullptr || n <= per || (mask != nullptr && mask->ne[3] != 1 && mask->ne[3] != n)) {
        return false;
    }
    for (int64_t s0 = 0; s0 < n; s0 += per) {
        const int64_t ns = std::min(per, n - s0);
        ggml_tensor q = *Q;
        q.ne[3] = ns;
        q.data  = (char *) Q->data + s0*Q->nb[3];
        ggml_tensor m = mask != nullptr ? *mask : ggml_tensor {};
        if (mask != nullptr && mask->ne[3] == n) {
            m.ne[3] = ns;
            m.data  = (char *) mask->data + s0*mask->nb[3];
        }
        ggml_tensor r = *rows;
        r.ne[1] = ns;
        r.data  = (char *) rows->data + s0*rows->nb[1];
        ggml_tensor d = *dst;
        d.ne[3]  = ns;
        d.data   = (char *) dst->data + s0*dst->nb[3];
        d.src[0] = &q;
        d.src[3] = mask != nullptr ? &m : nullptr;
        d.src[5] = &r;
        ggml_cuda_flash_attn_ext_dispatch(ctx, &d);
    }
    return true;
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    if (ggml_flash_attn_ext_has_tail(dst)) {
        ggml_cuda_flash_attn_ext_tail(ctx, dst);
        return;
    }
    if (ggml_cuda_flash_attn_ext_rows_sliced(ctx, dst)) {
        return;
    }
    ggml_cuda_flash_attn_ext_dispatch(ctx, dst);
}

static void ggml_cuda_flash_attn_ext_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int device = ggml_cuda_get_device();
    if (ggml_cuda_fattn_pad72_applies(device, ggml_cuda_info().devices[device].cc, dst)) {
        ggml_cuda_flash_attn_ext_pad72(ctx, dst);
        return;
    }
    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    if (ggml_flash_attn_ext_has_tail(dst)) {
        return ggml_cuda_flash_attn_ext_tail_supported(device, dst);
    }
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}

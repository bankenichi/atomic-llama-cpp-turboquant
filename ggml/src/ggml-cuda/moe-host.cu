// GGML_OP_MOE_HOST: the device half of the hosted MoE (see ggml_moe_host_publish in ggml.h).
//
// The protocol and the kernels follow Basalt's per-token doorbell (https://github.com/jesdga95/basalt, v0.7.2, commit
// c696074aa19b348df8efcdf2ce5da31f3a61293e, MIT, (c) 2026 Jesús Gulfo; licence in licenses/LICENSE-basalt):
// moe_host_publish_kernel is adapted from doorbell_publish_res_kernel, moe_host_wait_kernel from
// doorbell_abort_wait_kernel and moe_host_gather_kernel from copy_rows_from_mapped_kernel, all in Basalt's
// src/kernels/cuda/elementwise.cu. Changes: several tokens per publish with strided ids, the slots and miss flags
// written for ggml_mul_mat_id (Basalt's moe_hit_select keeps a list of hits instead), a per-layer publish count kept
// in device memory and stored to the host (Basalt increments one host word), the wait skipped in a layer without a
// miss, and the gather replacing the rows of the misses (Basalt zeroes the rows of the hits and adds).
// Written by an AI agent (Claude Opus 5.5) for the fork's owner.

#include "moe-host.cuh"

#include "ggml-backend-impl.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_MOE_HOST 1
#include "basalt/doorbell.cuh"
#endif

#ifdef GGML_CUDA_MOE_HOST

// one block: the slots and the miss flags of every selected expert, then the mailbox, then the publish count
static __global__ void moe_host_publish_kernel(
        const char * __restrict__ x, const int64_t x_nb1, const char * __restrict__ ids, const int64_t ids_nb1,
        const int32_t * __restrict__ res, const int n_expert, const int n_embd, const int n_used, const int n_tokens,
        const int miss_slot, int32_t * __restrict__ pub, float * x_out, int32_t * ids_out, int32_t * info,
        uint32_t * seq, uint32_t * count, uint32_t * miss) {
    __shared__ int s_miss;
    if (threadIdx.x == 0) {
        s_miss = 0;
    }
    __syncthreads();

    const int n = n_used*n_tokens;
    int my_miss = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int t = i / n_used;
        const int j = i % n_used;
        const int32_t e = *(const int32_t *) (ids + t*ids_nb1 + j*sizeof(int32_t));
        const int32_t s = e >= 0 && e < n_expert ? res[e] : -1;
        pub[i]     = s >= 0 ? s : miss_slot; // a slot with memory (the elastic KV takes the first ones), rows replaced
        pub[n + i] = s >= 0 ? 0 : 1;
        ids_out[i] = e;
        my_miss += s < 0;
    }
    if (my_miss > 0) {
        atomicAdd(&s_miss, my_miss);
    }
    __syncthreads();
    const int n_miss = s_miss;

    // the host reads the input only when there is a miss
    if (n_miss > 0) {
        for (int i = threadIdx.x; i < n_embd*n_tokens; i += blockDim.x) {
            const int t = i / n_embd;
            x_out[i] = ((const float *) (x + t*x_nb1))[i - t*n_embd];
        }
    }
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint32_t c = *count + 1;
        *count = c;
        *miss  = (uint32_t) n_miss;
        info[0] = n_tokens;
        info[1] = n_miss;
        info[2] = n_used;
        __threadfence_system();
        basalt::kernels::doorbell_store_release(seq, c);
    }
}

// one thread: wait for the host's outputs of this publish, unless there is no miss or the host gave up
static __global__ void moe_host_wait_kernel(const uint32_t * count, const uint32_t * miss, const uint32_t * flag,
        const uint32_t * abort) {
    if (*miss == 0) {
        return;
    }
    basalt::kernels::doorbell_spin(flag, *count, abort, 64);
}

// a block per selected expert: the cached output, or the host's output for a miss
template <typename T>
static __global__ void moe_host_gather_kernel(const int32_t * __restrict__ pub, const T * __restrict__ hits,
        const T * y, T * __restrict__ dst, const uint32_t * miss, const int64_t row, const int n) {
    const int i = blockIdx.x;
    const bool m = *miss != 0 && pub[n + i] != 0;
    const T * src = (m ? y : hits) + i*row;
    T * d = dst + i*row;
    for (int64_t c = threadIdx.x; c < row; c += blockDim.x) {
        d[c] = src[c];
    }
}

// ggml_host_input_copy: one block. Adapted from Basalt's wait_flag_ge_kernel and copy_from_mapped_kernel
// (src/kernels/cuda/elementwise.cu), which the verify's PLE side branch runs back to back (record_inputs.cpp,
// ple_fork). Changes: the run's number is counted in device memory (a CUDA graph replays fixed arguments), the wait
// takes the abort word, the copy reads the run's slot of two, and the run's number is stored in ack afterwards.
// n and slot count T elements (float4 when both and the pointers allow it).
template <typename T>
static __global__ void host_input_kernel(const T * src, T * dst, const int64_t n, const int64_t slot,
        const uint32_t * flag, const uint32_t * abort, uint32_t * ack, uint32_t * count) {
    __shared__ uint32_t s_want;
    __shared__ uint64_t s_waited;
    if (threadIdx.x == 0) {
        const uint32_t want = *count + 1;
        uint64_t t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        int until_abort = 64;
        for (;;) {
            if (abort && --until_abort == 0) {
                if (basalt::kernels::doorbell_load_relaxed(abort)) {
                    break;
                }
                until_abort = 64;
            }
            if ((int32_t) (basalt::kernels::doorbell_load_relaxed(flag) - want) >= 0) {
                cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
                break;
            }
            basalt::kernels::spin_pause();
        }
        uint64_t t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        *count = want;
        s_want = want;
        s_waited = t1 - t0;
    }
    __syncthreads();
    // mapped memory the host wrote after the launch: read through, not from a cached line
    const T * s = src + (s_want & 1)*slot;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = __ldcv(s + i);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        ack[1] = (uint32_t) (s_waited < 0xffffffffu ? s_waited : 0xffffffffu);
        __threadfence_system();
        basalt::kernels::doorbell_store_release(ack, s_want);
    }
}

// prefill streaming: a stream query submits the work queued on the stream (WDDM batches submissions); not ready is
// not an error, so it must not linger as the last error
static void moe_host_submit(cudaStream_t stream) {
    if (cudaStreamQuery(stream) == cudaErrorNotReady) {
        (void) cudaGetLastError();
    }
}

#endif // GGML_CUDA_MOE_HOST

bool ggml_cuda_moe_host_supported(int cc, const ggml_tensor * op) {
#ifdef GGML_CUDA_MOE_HOST
    // system-scope atomics
    if (cc < GGML_CUDA_CC_PASCAL) {
        return false;
    }
    const ggml_moe_host_params p = ggml_get_moe_host_params(op);
    if (p.mode == GGML_MOE_HOST_INPUT) {
        return p.hi != nullptr && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
    }
    if (p.mh == nullptr) {
        return false;
    }
    if (p.mode == GGML_MOE_HOST_STREAM_WAIT_OP || p.mode == GGML_MOE_HOST_STREAM_DONE_OP) {
        return p.mh->stream != nullptr;
    }
    if (p.mode == GGML_MOE_HOST_PUBLISH) {
        return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_I32 && op->src[2]->type == GGML_TYPE_I32;
    }
    return p.mode == GGML_MOE_HOST_GATHER && op->src[1]->type == GGML_TYPE_F32;
#else
    GGML_UNUSED(cc);
    GGML_UNUSED(op);
    return false;
#endif
}

void ggml_cuda_op_moe_host(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#ifdef GGML_CUDA_MOE_HOST
    const ggml_moe_host_params p = ggml_get_moe_host_params(dst);
    const ggml_moe_host * mh = p.mh;
    const int il = p.il;
    cudaStream_t stream = ctx.stream();

    if (p.mode == GGML_MOE_HOST_INPUT) {
        const ggml_host_input * hi = p.hi;
        const int64_t n = ggml_nelements(dst);
        const bool vec4 = n % 4 == 0 && hi->slot % 4 == 0 && (uintptr_t) hi->src % 16 == 0 &&
            (uintptr_t) dst->data % 16 == 0;
        if (vec4) {
            host_input_kernel<float4><<<1, 256, 0, stream>>>((const float4 *) hi->src, (float4 *) dst->data, n/4,
                hi->slot/4, hi->flag, hi->abort, hi->ack, hi->count);
        } else {
            host_input_kernel<float><<<1, 256, 0, stream>>>(hi->src, (float *) dst->data, n, hi->slot, hi->flag,
                hi->abort, hi->ack, hi->count);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // prefill streaming: the result is a view of src[0], the op only orders the stream with the caller's copy stream
    if (p.mode == GGML_MOE_HOST_STREAM_WAIT_OP) {
        // submit the work queued so far before the hook may block on the copies (WDDM batches submissions)
        moe_host_submit(stream);
        auto * ev = (ggml_backend_event_t) mh->stream(mh->stream_user, GGML_MOE_HOST_STREAM_WAIT, il);
        if (ev != nullptr) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, (cudaEvent_t) ev->context, 0));
        }
        return;
    }
    if (p.mode == GGML_MOE_HOST_STREAM_DONE_OP) {
        auto * ev = (ggml_backend_event_t) mh->stream(mh->stream_user, GGML_MOE_HOST_STREAM_RECORD, il);
        if (ev != nullptr) {
            CUDA_CHECK(cudaEventRecord((cudaEvent_t) ev->context, stream));
            moe_host_submit(stream);
            mh->stream(mh->stream_user, GGML_MOE_HOST_STREAM_RECORDED, il);
        }
        return;
    }

    if (p.mode == GGML_MOE_HOST_PUBLISH) {
        const ggml_tensor * x   = dst->src[0];
        const ggml_tensor * ids = dst->src[1];
        const ggml_tensor * res = dst->src[2];
        const int n_used   = (int) ids->ne[0];
        const int n_tokens = (int) ids->ne[1];
        moe_host_publish_kernel<<<1, 1024, 0, stream>>>(
            (const char *) x->data, x->nb[1], (const char *) ids->data, ids->nb[1], (const int32_t *) res->data,
            (int) ggml_nelements(res), (int) x->ne[0], n_used, n_tokens, p.aux, (int32_t *) dst->data,
            mh->x + (size_t) il*mh->n_tokens*mh->n_embd, mh->ids + (size_t) il*mh->n_tokens*mh->n_used,
            mh->info + 4*(size_t) il, mh->seq + il, mh->count + il, mh->miss + il);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    GGML_ASSERT(p.mode == GGML_MOE_HOST_GATHER);
    const ggml_tensor * pub  = dst->src[0];
    const ggml_tensor * hits = dst->src[1];
    const int n = (int) (pub->ne[0]*pub->ne[1]);
    const int64_t row = hits->ne[0];

    moe_host_wait_kernel<<<1, 1, 0, stream>>>(mh->count + il, mh->miss + il, mh->flag + il, mh->abort);
    CUDA_CHECK(cudaGetLastError());

    const bool vec4 = row % 4 == 0 && (uintptr_t) hits->data % 16 == 0 && (uintptr_t) dst->data % 16 == 0 &&
        (uintptr_t) mh->y % 16 == 0;
    if (vec4) {
        moe_host_gather_kernel<float4><<<n, 128, 0, stream>>>((const int32_t *) pub->data, (const float4 *) hits->data,
            (const float4 *) mh->y, (float4 *) dst->data, mh->miss + il, row/4, n);
    } else {
        moe_host_gather_kernel<float><<<n, 128, 0, stream>>>((const int32_t *) pub->data, (const float *) hits->data,
            mh->y, (float *) dst->data, mh->miss + il, row, n);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("GGML_OP_MOE_HOST is not supported by this build");
#endif
}

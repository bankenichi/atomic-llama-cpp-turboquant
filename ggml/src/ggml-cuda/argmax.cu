#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(const float * __restrict__ x, int32_t * __restrict__ dst, const int64_t ncols) {
    const int64_t row = blockIdx.x;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    const float * rowx = x + row * ncols;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col];
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

// Ported from Basalt v0.7.2 (MIT, https://github.com/jesdga95/basalt, commit c696074aa19b348df8efcdf2ce5da31f3a61293e),
// src/kernels/cuda/sampler.cu: `sampler_greedy_cluster_kernel` with its helpers `am_take` / `am_merge`, and its launch
// `sample_greedy_cluster`. Changes: the names (argmax_cluster_*), a signed 64-bit row stride, the launch returns false
// instead of exiting on a launch error, and the "can it run" check is kept per device as there. Basalt's comment:
//
// THE SAME ARGMAX ON A THREAD-BLOCK CLUSTER, FOR THE CALLS WITHOUT PENALTIES.  One block per token reading a long row
// on one SM with one load in flight per thread is latency-bound, for every verify window and every draft step.  Here a
// cluster of `kAmCtas` CTAs shares the row, each thread keeps four loads in flight, and the CTAs' results meet in CTA
// 0's shared memory (distributed shared memory).
//
// The answer is a function of the row alone: the LOWEST index whose value is the largest non-NaN value above -inf
// (each thread walks its elements in ascending order with a strict `>`, and every merge takes the larger value or, on
// equality, the smaller index - an order-free rule), and 0 when there is none (all -inf / NaN). NaN never wins a `>`.
//
// Barriers: a relaxed cluster arrive at entry, waited before the remote store (CTA 0 must be running); each CTA's
// result goes to slot `rank` of CTA 0, released by the next arrive; CTAs 1.. then exit (a cluster wait counts the
// threads that have not exited) and CTA 0 waits, reads its own slots, and writes the token.
static constexpr int kAmCtas    = 8;    // CTAs per row (the portable cluster size)
static constexpr int kAmThreads = 1024;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define ARGMAX_CLUSTER 1
#else
#define ARGMAX_CLUSTER 0 // older targets: a trap, never launched (argmax_cluster_launch checks)
#endif
#if ARGMAX_CLUSTER
static __device__ __forceinline__ void argmax_cluster_take(float s, int v, float & bv, int & best) {
    if (s > bv) { bv = s; best = v; }
}
static __device__ __forceinline__ void argmax_cluster_merge(float ov, int oi, float & bv, int & best) {
    if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
}
#endif
// grid (kAmCtas, n_rows), cluster (kAmCtas, 1, 1), kAmThreads threads
static __global__ void __launch_bounds__(kAmThreads) argmax_cluster_f32(const float * __restrict__ x, int n_cols,
                                                                         int64_t stride, int32_t * __restrict__ dst) {
#if ARGMAX_CLUSTER
    __shared__ float sv[32];
    __shared__ int   si[32];
    __shared__ float cv[kAmCtas]; // on CTA 0: each CTA's result
    __shared__ int   ci[kAmCtas];
    unsigned rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    const float * l = x + (int64_t) blockIdx.y * stride;
    float bv   = __int_as_float(0xff800000); // -inf; `n_cols` is "no candidate"
    int   best = n_cols;
    constexpr int S = kAmCtas * kAmThreads;
    int v = (int) rank * kAmThreads + (int) threadIdx.x;
    for (; v + 3 * S < n_cols; v += 4 * S) { // four independent loads, then taken in ascending order
        const float x0 = l[v], x1 = l[v + S], x2 = l[v + 2 * S], x3 = l[v + 3 * S];
        argmax_cluster_take(x0, v, bv, best);
        argmax_cluster_take(x1, v + S, bv, best);
        argmax_cluster_take(x2, v + 2 * S, bv, best);
        argmax_cluster_take(x3, v + 3 * S, bv, best);
    }
    for (; v < n_cols; v += S) {
        argmax_cluster_take(l[v], v, bv, best);
    }
    for (int off = 16; off > 0; off >>= 1) {
        argmax_cluster_merge(__shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, best, off), bv, best);
    }
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = best; }
    __syncthreads();
    if (warp == 0) {
        bv   = sv[lane];
        best = si[lane];
        for (int off = 16; off > 0; off >>= 1) {
            argmax_cluster_merge(__shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, best, off), bv, best);
        }
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); // CTA 0 runs
    if (threadIdx.x == 0) {
        uint64_t a;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &cv[rank]), "r"(0u));
        *reinterpret_cast<float *>(a) = bv;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &ci[rank]), "r"(0u));
        *reinterpret_cast<int *>(a) = best;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    if (rank != 0) {
        return;
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (warp == 0) {
        bv   = lane < kAmCtas ? cv[lane] : __int_as_float(0xff800000);
        best = lane < kAmCtas ? ci[lane] : n_cols;
        for (int off = 16; off > 0; off >>= 1) {
            argmax_cluster_merge(__shfl_down_sync(0xFFFFFFFFu, bv, off), __shfl_down_sync(0xFFFFFFFFu, best, off), bv, best);
        }
        if (lane == 0) {
            dst[blockIdx.y] = (best < n_cols) ? best : 0;
        }
    }
#else
    GGML_UNUSED(x); GGML_UNUSED(n_cols); GGML_UNUSED(stride); GGML_UNUSED(dst);
    NO_DEVICE_CODE;
#endif
}

// Basalt's `sample_greedy_cluster`: false (nothing launched) where the cluster kernel cannot run
static bool argmax_cluster_launch(const float * x, int64_t n_rows, int64_t n_cols, int64_t stride, int32_t * dst,
                                  cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12000
    if (n_rows <= 0 || n_rows > 65535 || n_cols <= 0 || n_cols > INT32_MAX - 4 * kAmCtas * kAmThreads) {
        return false;
    }
    // per device: 1 the cluster kernel runs here, 2 it does not - thread-block clusters, code built for them (an
    // older target's code holds a trap: the binary version says which), and room for one cluster of kAmCtas CTAs
    static int ok[GGML_CUDA_MAX_DEVICES] = {};
    const int dev = ggml_cuda_get_device();
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id               = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = kAmCtas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim            = dim3(kAmCtas, 1, 1);
    cfg.blockDim           = dim3(kAmThreads, 1, 1);
    cfg.dynamicSmemBytes   = 0;
    cfg.stream             = stream;
    cfg.attrs              = at;
    cfg.numAttrs           = 1;
    if (ok[dev] == 0) {
        int clusters = 0;
        cudaFuncAttributes fa{};
        const bool runs = ggml_cuda_info().devices[dev].cc >= 900 &&
                          cudaFuncGetAttributes(&fa, argmax_cluster_f32) == cudaSuccess &&
                          fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, (void *) argmax_cluster_f32, &cfg) == cudaSuccess &&
                          clusters >= 1;
        (void) cudaGetLastError();
        ok[dev] = runs ? 1 : 2;
    }
    if (ok[dev] != 1) {
        return false;
    }
    cfg.gridDim = dim3(kAmCtas, (unsigned) n_rows, 1);
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, argmax_cluster_f32, x, (int) n_cols, stride, dst));
    return true;
#else
    GGML_UNUSED(x); GGML_UNUSED(n_rows); GGML_UNUSED(n_cols); GGML_UNUSED(stride); GGML_UNUSED(dst); GGML_UNUSED(stream);
    return false;
#endif
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    // fork (round K3, D3): a long row (a vocabulary) on a cluster of CTAs, as Basalt's greedy sampler does
    // (GGML_CUDA_ARGMAX_CLUSTER=0 keeps one block a row)
    static const bool cluster_on = [] {
        const char * e = getenv("GGML_CUDA_ARGMAX_CLUSTER");
        return e == nullptr || atoi(e) != 0;
    }();
    if (cluster_on && ne00 >= 4 * kAmCtas * kAmThreads && argmax_cluster_launch(src0_d, nrows, ne00, ne00, dst_d, stream)) {
        return;
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
}

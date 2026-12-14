// Glue (round K, design f of the Basalt port): GGML_OP_HC_MIX on Basalt's hyper-connection read of verify windows.
// Written for the fork; the read is Basalt's, unchanged (basalt/src/models/qwen4exp/kernels/hc_fp8_mix.cu, target
// ggml-basalt-hc-fp8-mix; src/basalt/PORTED.md). See basalt-hc.cuh.

#include "basalt-hc.cuh"
#include "basalt-wgemm.cuh"

#if !defined(GGML_CUDA_BASALT)

bool ggml_cuda_basalt_hc_mix_supported(const ggml_tensor *, int) { return false; }
void ggml_cuda_basalt_hc_mix(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("hc read: not built"); }
void ggml_cuda_basalt_hc_forget(const void *, size_t) {}

#else

#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <mutex>
#include <unordered_map>

namespace bk = basalt::kernels;

// the geometry hc_fp8_mix.cu is compiled for (hc_fp8_mix_internal.hpp) and the widest window it reads at once
static constexpr int64_t k_hc_width   = 2048;
static constexpr int64_t k_hc_streams = 4;
static constexpr int64_t k_hc_rank    = 256;
static constexpr int64_t k_hc_window  = 512;

bool ggml_cuda_basalt_hc_mix_supported(const ggml_tensor * op, int cc) {
    if (op->op != GGML_OP_HC_MIX || !ggml_cuda_basalt_opt_in(cc, "hcmix")) {
        return false;
    }
    const ggml_tensor * r      = op->src[0];
    const ggml_tensor * w_norm = op->src[3];
    const ggml_tensor * w_down = op->src[4];
    const ggml_tensor * s_down = op->src[5];
    const ggml_tensor * w_up   = op->src[6];
    const ggml_tensor * s_up   = op->src[7];
    const ggml_tensor * w_inj  = op->src[8];
    // the types, layouts and the shapes' agreement are the op's (ggml_hc_mix); here the compiled shape
    if (r->ne[0] != k_hc_width || r->ne[1] != k_hc_streams || w_down->ne[1] != k_hc_rank) {
        return false;
    }
    // the matrices in device memory: the read's registry keys a matrix by its address, and a matrix in host memory
    // would be copied to a new address for every evaluation
    for (const ggml_tensor * w : { w_norm, w_down, s_down, w_up, s_up, w_inj }) {
        if (w != nullptr && w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer)) {
            return false;
        }
    }
    return true;
}

// the row scales in BF16 (round to nearest even), the form Basalt's read takes
static __global__ void hc_scales_to_bf16(const float * __restrict__ x, uint16_t * __restrict__ y, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t u = __float_as_uint(x[i]);
        u += 0x7fffu + ((u >> 16) & 1u);
        y[i] = (uint16_t) (u >> 16);
    }
}

namespace {
struct hc_copy {
    const void * scales_src; // the F32 row scales the copy was made from
    uint16_t   * bf16;       // [rows] BF16, device
    int64_t      rows;
};
std::mutex                                     g_hc_mu;
std::unordered_map<const void *, hc_copy>      g_hc_copies; // by the E4M3 matrix's address
} // namespace

// the matrix w (E4M3 [rows][K]) with its row scales s registered for the read: once per matrix address, again when the
// scales at that address are another tensor's (a model loaded where another was)
static void hc_register(const ggml_tensor * w, const ggml_tensor * s, cudaStream_t stream) {
    const int64_t rows = w->ne[1];
    std::lock_guard<std::mutex> lock(g_hc_mu);
    hc_copy & c = g_hc_copies[w->data];
    if (c.bf16 != nullptr && c.scales_src == s->data && c.rows == rows) {
        return;
    }
    if (c.bf16 == nullptr || c.rows != rows) {
        CUDA_CHECK(cudaMalloc((void **) &c.bf16, (size_t) rows*sizeof(uint16_t)));
    }
    c.scales_src = s->data;
    c.rows       = rows;
    hc_scales_to_bf16<<<(unsigned) ((rows + 255)/256), 256, 0, stream>>>((const float *) s->data, c.bf16, (int) rows);
    CUDA_CHECK(cudaGetLastError());
    bk::hc_fp8_mix_register(w->data, (const std::uint8_t *) w->data, c.bf16);
}

void ggml_cuda_basalt_hc_forget(const void * base, size_t size) {
    const auto inside = [&](const void * p) {
        return (const char *) p >= (const char *) base && (const char *) p < (const char *) base + size;
    };
    std::lock_guard<std::mutex> lock(g_hc_mu);
    for (auto it = g_hc_copies.begin(); it != g_hc_copies.end();) {
        if (inside(it->first) || inside(it->second.scales_src)) {
            // Basalt's registry keeps its entry for this address until hc_register registers the next matrix there
            // (every read registers first), so the copy is not read after this
            CUDA_CHECK(cudaFree(it->second.bf16));
            it = g_hc_copies.erase(it);
        } else {
            ++it;
        }
    }
}

void ggml_cuda_basalt_hc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * r      = dst->src[0];
    const ggml_tensor * bo     = dst->src[1];
    const ggml_tensor * inj    = dst->src[2];
    const ggml_tensor * w_norm = dst->src[3];
    const ggml_tensor * w_down = dst->src[4];
    const ggml_tensor * s_down = dst->src[5];
    const ggml_tensor * w_up   = dst->src[6];
    const ggml_tensor * s_up   = dst->src[7];
    const ggml_tensor * w_inj  = dst->src[8];
    cudaStream_t stream = ctx.stream();

    const int64_t N = k_hc_width;
    const int64_t H = k_hc_streams;
    const int64_t D = H*N;
    const int64_t T = r->ne[2];
    const float eps = ggml_get_op_params_f32(dst, 0);

    // the read's vector loads and stores take 16-byte rows (ggml's buffers are aligned far beyond that; a view of
    // another tensor's plane starts at a multiple of 16 bytes)
    for (const ggml_tensor * t : { r, bo, inj, w_norm, w_down, w_up, w_inj, (const ggml_tensor *) dst }) {
        GGML_ASSERT((t == nullptr || ((uintptr_t) t->data & 15) == 0) && "hc read: a tensor is not 16-byte aligned");
    }

    hc_register(w_down, s_down, stream);
    hc_register(w_up,   s_up,   stream);

    ggml_cuda_basalt_log_once("hcmix", "hc read runs %s: %lld tokens, %s write, %s inject", w_down->name, (long long) T,
        bo ? "with the previous half's" : "no", w_inj ? "with the" : "no");

    float * out     = (float *) dst->data;
    float * out_mix = out + T*D;
    float * out_inj = out_mix + T*N;

    for (int64_t t0 = 0; t0 < T; t0 += k_hc_window) {
        const int64_t m = std::min(k_hc_window, T - t0);
        bk::HcFusedArgs a;
        a.T          = (int) m;
        a.n_embd     = (int) N;
        a.R          = (const float *) r->data + t0*D;
        a.R_out      = out + t0*D;
        a.apply      = bo != nullptr;
        a.bo_prev    = bo  ? (const float *) bo->data  + t0*N : nullptr;
        a.inj_prev   = inj ? (const float *) inj->data + t0*H : nullptr;
        a.w_norm     = (const float *) w_norm->data;
        // the registry's keys: the E4M3 matrices' addresses
        a.w_down     = (const uint16_t *) w_down->data;
        a.w_up       = (const uint16_t *) w_up->data;
        a.w_inject   = w_inj ? (const uint16_t *) w_inj->data : nullptr;
        a.eps        = eps;
        a.inject_out = w_inj ? out_inj + t0*H : nullptr;
        a.mixed      = out_mix + t0*N;
        const bool ok = bk::hc_fp8_mix_read(a, stream);
        GGML_ASSERT(ok && "hc read: the matrices have no registered copy");
    }
    // the op's inject plane is 0 without an inject matrix (the read does not write it then)
    if (w_inj == nullptr) {
        CUDA_CHECK(cudaMemsetAsync(out_inj, 0, (size_t) (T*H)*sizeof(float), stream));
    }
}

#endif // GGML_CUDA_BASALT

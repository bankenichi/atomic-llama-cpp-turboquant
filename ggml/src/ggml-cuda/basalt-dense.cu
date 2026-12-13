// Glue (rounds K1 and K2 of the Basalt port): ggml's MUL_MAT of row-scaled int8 weights on Basalt's dense_sk, and at
// prompt widths on Basalt's int8 prompt GEMM. Written for the fork; the kernels are Basalt's
// (basalt/src/models/qwen4exp/kernels/dense_sk.cu, basalt/src/prefill/i8_gemm.cu; see src/basalt/PORTED.md).

#include "basalt-dense.cuh"

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// the ported kernels are built for CUDA only (ggml-cuda/CMakeLists.txt); HIP and MUSA never take the I8 path
bool ggml_cuda_basalt_dense_supported(const ggml_tensor *, int) { return false; }
void ggml_cuda_basalt_dense(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("int8 rows: CUDA only"); }
#else

#include "quantize.cuh"

#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"

#if defined(GGML_CUDA_BASALT)
#include "basalt-wgemm.cuh"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/i8_gemm.hpp"

namespace i8p = basalt::prefill::i8;

// Round K2: a prompt chunk's int8 product on Basalt's prompt GEMM (basalt/src/prefill/i8_gemm.cu, target
// ggml-basalt-prefill-i8, W8A8 on the int8 tensor cores), as Basalt's prompt path runs its int8 projections: above the
// 16 columns of a verify window (Basalt's decode and verify steps read dense_sk), weights of whole 128-row tiles and
// 128-value k-tiles. The activations are Basalt's int8 plane, one FP32 scale a row (amax / 127), where dense_sk reads
// q8_1 rows (one scale per 32 values): coarser, measured at a mean KLD of 0.025 on the Swift pack's prompt (one scale
// over a token's 2,048 values against one per 32), so it is opt-in (GGML_CUDA_BASALT_ON=i8prompt), as Basalt's FP4
// activations for the experts are.
static constexpr int64_t k_basalt_i8_prompt_min_cols = 17;
// The split-K workspace the GEMM may use where its output tiles alone leave SMs idle (the bits are the same without)
static constexpr size_t k_basalt_i8_ws_max = 32u << 20;

static bool basalt_i8_prompt_ok(const ggml_tensor * a, const ggml_tensor * b, int64_t ncols, int cc) {
    if (ncols < k_basalt_i8_prompt_min_cols || !ggml_cuda_basalt_opt_in(cc, "i8prompt")) {
        return false;
    }
    if (a->ne[0] % 128 != 0 || a->ne[1] % 128 != 0 || ((uintptr_t) a->data & 15) != 0) {
        return false;
    }
    // the activations: rows of K floats nb[1] apart (a 3D/4D src1 flattened only when contiguous)
    return b->ne[0] % 4 == 0 && ((b->ne[2] == 1 && b->ne[3] == 1) || ggml_is_contiguous(b));
}
#endif

#include <algorithm>

// dense_sk takes K = 2048 or 4096 and n_out a multiple of 8 (a warp a row, eight rows a block). src1 is read through
// q8_1 rows, so any F32 layout with contiguous values works; the columns of a 3D/4D src1 are flattened.
bool ggml_cuda_basalt_dense_supported(const ggml_tensor * op, int cc) {
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    const ggml_tensor * s = ggml_get_src_scale(op, 0);
    if (op->op != GGML_OP_MUL_MAT || a->type != GGML_TYPE_I8 || b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (s == nullptr || s->type != GGML_TYPE_F32 || ggml_nelements(s) != a->ne[1] || !ggml_is_contiguous(s) ||
            ggml_get_src_scale(op, 1) != nullptr) {
        return false;
    }
    if ((a->ne[0] != 2048 && a->ne[0] != 4096) || a->ne[1] % 8 != 0 || a->ne[2] != 1 || a->ne[3] != 1 ||
            !ggml_is_contiguous(a) || b->nb[0] != sizeof(float) || !ggml_is_contiguous(op)) {
        return false;
    }
    // the dp4a tiles need sm_61 (the tensor-core form, sm_80, is used only where it exists)
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_DP4A;
}

void ggml_cuda_basalt_dense(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    const ggml_tensor * s = ggml_get_src_scale(dst, 0);
    cudaStream_t stream = ctx.stream();

    const int64_t K     = a->ne[0];
    const int64_t n_out = a->ne[1];
    const int64_t ncols = b->ne[1]*b->ne[2]*b->ne[3];
    const size_t  row_q = (size_t) (K / QK8_1) * sizeof(block_q8_1);
    const int     cc    = ggml_cuda_info().devices[ctx.device].cc;

#if defined(GGML_CUDA_BASALT)
    if (basalt_i8_prompt_ok(a, b, ncols, cc)) {
        ggml_cuda_basalt_log_once("i8prompt", "i8 gemm_segmented runs %s, K %lld into %lld rows, %lld columns", a->name,
            (long long) K, (long long) n_out, (long long) ncols);
        const int64_t ld = b->ne[2] == 1 && b->ne[3] == 1 ? (int64_t) (b->nb[1]/sizeof(float)) : K;
        ggml_cuda_pool_alloc<char> plane(ctx.pool(), i8p::plane_bytes(ncols, K));
        i8p::quantize(b->data, i8p::In::F32, ncols, K, ld, plane.get(), stream);
        i8p::Segment seg;
        seg.w      = a->data;
        seg.rows   = n_out;
        seg.dst    = dst->data;
        seg.ld_dst = n_out;
        seg.scales = (const float *) s->data;
        const size_t ws_bytes = std::min((size_t) 16*(size_t) ncols*(size_t) n_out*sizeof(int32_t), k_basalt_i8_ws_max);
        ggml_cuda_pool_alloc<char> ws(ctx.pool(), ws_bytes);
        i8p::gemm_segmented(&seg, 1, K, plane.get(), ncols, i8p::Epilogue::Store, stream, ws.get(), ws_bytes);
        return;
    }
#endif

    ggml_cuda_pool_alloc<char> xq(ctx.pool(), (size_t) ncols * row_q);
    quantize_row_q8_1_cuda(b->data, b->type, nullptr, xq.get(), GGML_CUDA_Q8_1_AOS, K,
        b->nb[1]/sizeof(float), b->nb[2]/sizeof(float), b->nb[3]/sizeof(float), K, b->ne[1], b->ne[2], b->ne[3], stream);

#if defined(GGML_CUDA_BASALT)
    // GGML_CUDA_BASALT_ON=i8row: up to 8 columns on Basalt's shared int8-row MMVQ, native_i8row_mmvq
    // (basalt/src/kernels/cuda/native_mmvq.cu, target kernels), instead of dense_sk's dp4a tiles. Opt-in: on the pack's
    // decode shapes it is slower than dense_sk except on the output head (docs/development/basalt-port.md, K1 step 4).
    // It reads the row scales right after the codes, as a pack stores them: the loader creates a weight's scale tensor
    // right after the weight, so their device copies are adjacent too. Checked here; dense_sk otherwise.
    if (ncols <= 8 && K % 256 == 0 && ((uintptr_t) a->data & 3) == 0 && ggml_cuda_basalt_opt_in(cc, "i8row")) {
        if ((const char *) s->data == (const char *) a->data + n_out*K) {
            ggml_cuda_basalt_log_once("i8row", "native_i8row_mmvq runs %s, K %lld into %lld rows, %lld columns", a->name,
                (long long) K, (long long) n_out, (long long) ncols);
            basalt::kernels::native_i8row_mmvq(a->data, xq.get(), (float *) dst->data, (int) K, (int) n_out, (int) ncols,
                stream);
            return;
        }
        ggml_cuda_basalt_log_once("i8row-apart", "%s: the row scale is not right after the codes, dense_sk", a->name);
    }
#endif

    GGML_ASSERT(basalt::kernels::dense_sk_supported((int) K, (int) std::min<int64_t>(ncols, 8), (int) n_out, 0, a->data, nullptr,
        xq.get()) && "int8 rows: weights or q8_1 rows not aligned for dense_sk");

    // below sm_80 the tensor-core form does not exist: windows of eight columns at most per call
    const int64_t step = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE ? ncols : 8;
    for (int64_t c = 0; c < ncols; c += step) {
        const int64_t n = std::min(step, ncols - c);
        basalt::kernels::dense_sk(a->data, (float *) dst->data + c*n_out, (int) n_out, nullptr, nullptr, 0,
            xq.get() + c*row_q, (int) K, (int) n, stream, (const float *) s->data, nullptr);
    }
}

#endif // GGML_USE_HIP || GGML_USE_MUSA

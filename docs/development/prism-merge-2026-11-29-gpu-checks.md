# Prism merge 2026-11-29: GPU checks of the round-2 fixes

Written by an AI agent (Claude Opus 5.5) for the owner. The branch is `integration/prism-2026-11-26`
(PrismML-Eng/llama.cpp `prism` 43f31f400 merged into the fork); the independent review is
[`reviews/2026-11-prism-merge--claude-sonnet-5.5.md`](reviews/2026-11-prism-merge--claude-sonnet-5.5.md).
All numbers are `test-backend-ops test -b CUDA0` runs of CUDA 12.8 builds.

## RTX 5080 (cc 12.0, sm_120a build)

| Build | Run | Result |
|---|---|---|
| merge `eda184843` | whole suite | stopped at `FLASH_ATTN_EXT(hsk=64, kv=512, nb=1, pq2_0m K/V)`: CUDA error: misaligned address |
| merge `eda184843` | the same case under compute-sanitizer memcheck | "Invalid __shared__ read of size 4 bytes" in `flash_attn_ext_vec<128, 1, pq2_0m, pq2_0m>`, address 0x480 + threadIdx.x |
| main `13c3941f7` | whole suite | 23073/23073 |
| with `b387a9d39` | that case under compute-sanitizer memcheck | 8/8, "ERROR SUMMARY: 0 errors" |
| with `b387a9d39` | `-o FLASH_ATTN_EXT -p "hsk=64,hsv=64,"` | 2061/2061 |
| with `b387a9d39` | `-o FLASH_ATTN_EXT` | 5248/5248 |
| with `b387a9d39` | whole suite | 23648/23648 |

`b387a9d39` works around an NVVM miscompile (CUDA 12.8, sm_120a): in the vector FlashAttention
kernel's Q staging only the first lane of each 8-lane group stored the q8_1 scale; NVVM simplified
the store address with that lane condition and reused it for the unconditional load after
`__syncthreads`. The PTX loaded `[KQ + tid + 128]` instead of `[KQ + (tid & 120) + 128]` (SASS
`LDS R0, [R4+UR4+0x80]` with R4 = SR_TID.X). A scan of the SASS of every vector FA instance found it
in the four one-column pq2_0m-pq2_0m kernels for sm_120a only. With every lane storing the
(identical) scale, PTX and SASS address `KQ + (tid & 120) + 128` (`STS.64` / `LDS [R0+UR4+0x80]`,
R0 = tid & 0x78).

To repeat the check after a CUDA toolkit upgrade (no GPU needed): build `ggml-cuda` for the
architecture, dump the SASS of the vec instances with `cuobjdump -sass` and run
`python scripts/cuda-scan-raw-tid-lds.py <files>` (or `--cuobjdump <object files or ggml-cuda DLL>`); the
script's header has the exact commands. It exits with 1 when any shared load is addressed by the raw
`SR_TID.X` register. On the SASS dumps of this round it reports the four pq2_0m-pq2_0m kernels before
`b387a9d39` and nothing after it.

`MUL_MAT(type_a=pq2_0, m=1, n=1|2, k=1024)`, 20 runs each, failures for n=1 / n=2:

| Build | default | `GGML_CUDA_PREFILL_OPT=0` |
|---|---|---|
| merge `eda184843` | 5 / 1 | 2 / 0 |
| main `13c3941f7` | 4 / 1 | 2 / 2 |
| with `3ab6be592` | 0 / 0 | 0 / 0 |

The check, not the kernel, was wrong (`3ab6be592`): the CPU reference quantizes the activations to
Q8_K, CUDA to q8_1, and with one or two outputs NMSE is a relative error that random cancellation
makes large; a correct GPU fails it in about 14% (n=1) and 5% (n=2) of draws.

## GTX 1080 (cc 6.1, sm_61 build)

| Build | Run | Result |
|---|---|---|
| merge as of round 1 | `-o FLASH_ATTN_EXT -p "hsk=256"` | 477/498 (NaN/inf in 21 of the 22 hsk=256 nb=2 cases with quantized V) |
| with `e0419fb8f` | `-o FLASH_ATTN_EXT`, five runs in a row | 5188/5188 each |
| with `e0419fb8f` | whole suite | 23594/23594 |
| with `b387a9d39` as well | `-o FLASH_ATTN_EXT`, five runs in a row | 5188/5188 each |
| with `b387a9d39` as well | whole suite | 23594/23594 |
| `MUL_MAT(pq2_0, m=1, ...)` with the plain NMSE, 50 runs | | failures n=1 / n=2: 4 / 1 |

`e0419fb8f` leaves out the fork's sparse-V skip below sm_70: with that data-dependent branch the
sm_61 code from nvcc 12.8 and from the driver's PTX JIT both gave NaN/inf for D = 256 with two query
columns and quantized V, while the same predicate without a branch was correct.

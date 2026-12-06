# Packed binary-factor experts (`S1_32`)

Written by an AI agent (Claude Opus 5.5) for the owner. Status: on `main` through
`feat/packed-factor-experts-main`; developed on `int/stage3-qwen` (see Provenance).

## What a packed layer is

A binary-factor layer stores each feed-forward matrix as two sign matrices and two scale vectors:

    W = diag(s_post) * sign(U) * sign(V)^T * diag(s_pre)

with `V` of shape `[n_in, r]`, `U` of shape `[n_out, r]` and a rank `r` that is a multiple of 32. A layer
holds two banks in place of its feed-forward matrices: the fused gate+up bank (gate rows first, then up)
and the down bank. For an MoE layer every expert has its own factors; the router, the shared expert and
the activation are unchanged. A file may pack only some layers: a layer without factors loads its ordinary
tensors.

At the ranks used so far the experts take about 1 bit per weight (signs) plus the scales.

## The type `S1_32`

- Block: one `uint32` with 32 signs and nothing else (`block_s1_32`, 4 bytes, exactly 1 bit per weight).
  Bit j (bit j%8 of byte j/8) is element j: 1 is +1, 0 is -1, the convention of `Q1_0`.
- Quantization stores the sign (`x >= 0`, -0 and NaN give +1); dequantization gives exactly +-1, so the
  round trip returns the same bits. Every bit pattern is a valid row.
- `ggml_type` id **245**, `GGML_TYPE_COUNT` 246. File type `LLAMA_FTYPE_MOSTLY_S1_32_EXPS` = 245
  (gguf-py `LlamaFileType.MOSTLY_S1_32_EXPS`): binary-factor experts, every other tensor keeps its type.

### Why 245, and the collision rule

The id is written into model files, so it must not collide with an id that upstream or Prism gives to
another format. The fork keeps its private ids at 240 and above, far from both:

| source | ids in use (2026-12-06) | `GGML_TYPE_COUNT` |
|---|---|---|
| upstream `ggml-org/llama.cpp` master (`2ed8d0971`) | 0-43 (`F8_E4M3` = 43 is the last) | 44 |
| Prism `PrismML-Eng/llama.cpp` (`prism`, `ba8becbe8`) | upstream's, plus 142-145 | 146 |
| this fork | Prism's, plus TurboQuant 240-244 and `S1_32` 245 | 246 |

Upstream's `llama_ftype` ends at 42; Prism's file types are 141-144; the fork's are 240, 241 and 245.
Upstream added five types between August 2025 and October 2026 (39-43), so it is not close to 240.

Before merging upstream or Prism, check their `ggml.h` and `llama.h` for any id at or above 146. If one of
them ever claims 245, move the fork's type to a free id and normalize the old one in the GGUF reader, as
the fork already does for the legacy TurboQuant weight ids 45-46 (now 243-244), so that files written with
245 keep loading; note it in the enum comment and here.

## GGUF tensors

Per packed layer N, four tensors per bank: the signs as `.weight` (`S1_32`) and the scales as `.scale`
(F16, or F32) under the same base name.

| tensor | type | shape (ggml order) | meaning |
|---|---|---|---|
| `blk.N.ffn_gate_up_exps_v.weight` | S1_32 | `[n_embd, r_gu, n_expert]` | sign(V)^T of the gate+up bank |
| `blk.N.ffn_gate_up_exps_u.weight` | S1_32 | `[r_gu, 2*n_ff, n_expert]` | sign(U), gate rows first |
| `blk.N.ffn_gate_up_exps_v.scale` | F16 | `[n_embd, 1, n_expert]` | s_pre |
| `blk.N.ffn_gate_up_exps_u.scale` | F16 | `[2*n_ff, 1, n_expert]` | s_post |
| `blk.N.ffn_down_exps_v.weight` | S1_32 | `[n_ff, r_dn, n_expert]` | sign(V)^T of the down bank |
| `blk.N.ffn_down_exps_u.weight` | S1_32 | `[r_dn, n_embd, n_expert]` | sign(U) |
| `blk.N.ffn_down_exps_v.scale` | F16 | `[n_ff, 1, n_expert]` | s_pre |
| `blk.N.ffn_down_exps_u.scale` | F16 | `[n_embd, 1, n_expert]` | s_post |

A dense feed-forward (Qwen3.5) uses `blk.N.ffn_gate_up_{v,u}` and `blk.N.ffn_down_{v,u}` with the same
roles and no expert axis (scales `[n]`).

The loader (`create_tensor_factored_exps`, `create_tensor_factored_ffn` in `llama-model.cpp`) reads the
ranks from the file and checks every other dimension. It refuses a layer that has one bank only, a bank
with some of its four tensors missing, a sign tensor that is not `S1_32`, a scale that is neither F16 nor
F32, and a rank that is not a multiple of 32: a tensor of another type under these names would otherwise
load and compute a matrix product with another meaning.

`llama-quantize` copies `S1_32` tensors and their scales unchanged and writes file type 245 when the input
has them, so a packed file can be requantized for its other tensors.

## Model families

| architecture | what is packed |
|---|---|
| `granite-moe` | routed experts |
| `olmoe` | routed experts |
| `qwen35` (Qwen3.5 dense) | the dense SwiGLU feed-forward |
| `qwen35moe` (Qwen3.5/3.6 MoE) | routed experts of the trunk and of the MTP draft head |
| `qwen4exp` | routed experts of the trunk and of the MTP draft head |

Other architectures ignore the tensors above (the file then fails to load for missing expert tensors).

## Graph

`src/llama-factored.h` builds one bank; a test (`test-factored-experts`) uses the same function, so it
checks the graph the model runs.

- Experts (`llm_build_factored_mm_id`, called from `build_moe_ffn`): GET_ROWS of the selected experts'
  `s_pre` rows (ids flattened), MUL, MUL_MAT_ID with sign(V)^T, MUL_MAT_ID with sign(U), GET_ROWS of
  `s_post`, MUL. No `[n, n_expert, n_tokens]` tensor is materialized. The operand order puts each gather
  right before its MUL (ggml visits a node's first source first), which is what the CUDA fusion below needs.
- Dense (`llm_build_factored_mm`, `build_factored_ffn`): a cast of each scale to F32, MUL, two MUL_MAT,
  MUL; the gate+up result is split into gate and up by two views and goes through `swiglu_split`.
- Factored layers do not use the MoE cache (`llama_moe_cache`).
- Buffer probes: the expert scales are probed as GET_ROWS with one index row per matrix, the dense scales
  as a cast (CPY), so the scheduler places them where the ops that read them can run.

## CPU

- Default: activations quantized to Q8_0, and per 32-block the exact int32 sum of +-q times the block's
  scale (`ggml_vec_dot_s1_32_q8_0`, AVX2 and generic versions).
- Float reference path (`ggml_vec_dot_s1_32_f32`), for checking a packed model against its dense export:
  `GGML_S1_32_DOT=f32` (every S1_32 product), `f32_v` or `f32_u` (only the first or second product of each
  bank), `q8` (default). Read in `ggml_cpu_init`. Tests and tools switch it between graph computations
  through the CPU backend's proc address `ggml_backend_cpu_set_s1_32_dot_mode` (0 Q8_0, 1 F32, 2 first
  product only, 3 second only); it is deliberately not in a public header.
- `f32_v` and `f32_u` (modes 2 and 3) select the product by tensor name (`*_exps_v*`, `*_exps_u*`), so they
  act on expert banks only: the dense banks (`ffn_gate_up_v`, `ffn_down_u`, ...) stay on the Q8_0 path under
  them. They are measurement switches; `f32` covers every bank.

## CUDA

| route | when | arithmetic |
|---|---|---|
| mat-vec (MMVQ) | up to 8 columns, and MoE mat-vec | +-1 bytes x q8_1 with dp4a, exact int32 per block |
| tiled kernel (MMQ) | more columns, GPUs with Turing-class MMA (cc 7.5 and later; Ampere tile configurations) | Q8_0 tile layout with scale 1, int32 per block |
| cuBLAS | more columns elsewhere, or with `GGML_CUDA_S1_32_MMQ=0` | dequantized +-1, F32 compute type (TF32 where the handle allows) |

- The cuBLAS route always uses the F32 compute type: the signs carry no scale, so each sum has the
  activations' full magnitude (up to 2.1e5 measured on a Granite MoE model) and an F16 or BF16 GEMM
  overflows.
- Expert products in the tiled kernel use plain tiling instead of Stream-K, so a token's result does not
  depend on its batch (Stream-K split the K range at points of the MoE tile list that depend on how many
  tokens the other experts got). This is the only batch invariance there is: the dense S1_32 MUL_MAT
  (Qwen3.5's dense feed-forward) keeps Stream-K in the tiled kernel, so its K split depends on the batch, and
  the switch from mat-vec (up to 8 columns) to the tiled kernel (9 and more) changes the float summation order
  of every token. A micro-batch of up to 8 tokens and a larger one therefore differ in the last bits (in the
  validation below, GPU dense against GPU packed differs in the third digit between micro-batch 8 and 512).
- Fused scale gathers (`mul-gathered.cu`): GET_ROWS of an F16 scale table -> RESHAPE -> MUL in one kernel,
  bit-identical to the unfused ops. It fires only when every node between the gather and its MUL is a view
  or a no-op; anything else is computed unfused, never deferred. Every GET_ROWS whose result is reshaped is
  counted (fused or left unfused); tests read the counters through the CUDA registry proc addresses
  `ggml_backend_cuda_mul_gathered_stats` and `ggml_backend_cuda_mul_gathered_reset`. Once the process has
  met a gather of a binary-factor bank (its table a reshaped `[n, 1, n_expert]` scale, or its MUL's other
  operand an S1_32 MUL_MAT_ID), each new per-graph pattern prints
  `ggml_cuda: S1_32 scale gathers in a graph: F fused, U left unfused` to stderr and the totals print at
  exit; a model without such banks prints nothing (an F16 embedding gather that is reshaped is counted, not
  printed).

Switches (each prints one line when set; all off by default):

| variable | effect |
|---|---|
| `GGML_CUDA_S1_32_MMQ=0` | batched S1_32 products through the cuBLAS F32 route instead of the tiled kernel |
| `GGML_CUDA_S1_32_STREAM_K=1` | Stream-K for S1_32 expert products (faster on some shapes, not batch-invariant) |
| `GGML_CUDA_MUL_GATHERED=0` | no fused scale gathers (also off with `GGML_CUDA_DISABLE_FUSION=1`) |

## Other backends

S1_32 has kernels on the CPU and CUDA only. Every other backend refuses its ops in `supports_op`; the model
loader asks the same question when it places a weight (a MUL_MAT_ID or MUL_MAT probe), so the S1_32 weights
stay in host memory and the scheduler runs their products on the CPU. Checked by reading the code; none of
these backends was built or run for this work.

| backend | where S1_32 is refused |
|---|---|
| Metal | explicit check at the top of `ggml_metal_device_supports_op` (its GET_ROWS and mat-mul checks exclude types by list and would otherwise claim S1_32) |
| Vulkan | explicit check at the top of `ggml_backend_vk_device_supports_op` (its type lists already leave S1_32 out, except a same-type copy) |
| SYCL | explicit check at the top of `do_ggml_backend_sycl_device_supports_op` (its SET_ROWS check excludes types by list) |
| HIP, MUSA | the S1_32 cases of the CUDA `supports_op` (MUL_MAT, MUL_MAT_ID, GET_ROWS) and of the tiled kernel are compiled out |
| OpenCL, CANN, WebGPU, zDNN, ZenDNN, OpenVINO, Hexagon, ET | their checks for GET_ROWS, MUL_MAT and MUL_MAT_ID (where they have these ops) list the accepted types; S1_32 is not among them |
| BLAS | accepts a MUL_MAT of 32 or more tokens for any type with a float conversion: a dense S1_32 bank is then computed as +-1 floats times F32 activations (the float reference path's arithmetic); no MUL_MAT_ID |
| RPC | `supports_op` is true for every op (as upstream), so the server's backend decides: it must be the CPU or CUDA for a packed model |

## Tools

- `llama-logits-dump`: one model's logits at every position of token windows (llama-perplexity's windows of
  a text, or given token ids), written raw, or compared on the fly with a stored reference dump (KL per
  position in double precision), so only one model is in memory at a time.
- `llama-kld-compare`: several models in one process; every requested pair compared as KL(i || j) at every
  position of llama-perplexity's windows (position 0, the head, the scored half, all), with per-model
  flash attention, S1_32 precision (`-dot`), GPU layers and micro-batch size; `--capture` compares
  intermediate tensors by name, `--router-census` and `--print` show where routing departs.

## Tests

| test | what it checks |
|---|---|
| `test-s1-32` | traits, bit layout, round trip, the CPU quantizer, the Q8_0 dot against an exact double sum |
| `test-quantize-fns` | skips S1_32 (its error bounds for real values do not apply to a sign-only type) |
| `test-backend-ops` | S1_32 MUL_MAT, MUL_MAT_ID (bank shapes of every family, 1-512 tokens, both sides of each dispatch boundary, large activations), GET_ROWS; `MUL_GATHERED_ROWS` with tolerance 0 and, on CUDA, the fusion counters |
| `test-factored-experts` (and `-f32`) | the op sequence of `llama-factored.h` against a double reference and against F32 MUL_MAT_ID over the dense matrices, CPU Q8_0 and float paths, then every GPU of the build |
| `test-packed-experts` | a small Granite-MoE model dense and packed through llama: equal logits on the float path, activation-quantization noise on the Q8_0 path, the fully offloaded GPU run against the CPU, the loader's refusals (each must be the loader's message for its defect) |
| `test-factored-model` | test-llama-archs' random qwen35, qwen35moe, olmoe and qwen4exp models packed and dense, first layer and all layers, the MTP draft heads in an MTP context, the loader's refusals with their messages (CPU) |

## Validation

On `feat/packed-factor-experts-main`, 2026-12-06:

- Build: every commit of the branch builds on the CPU (x86, MSVC); the CUDA build for compute capability
  12.0 at the two CUDA commits and at the head, for 6.1 at the head. No compiler warning from a changed line.
- CPU: `ctest` 80 of 80 (all of the tests above included); `test-backend-ops -b CPU` 28,702 of 28,702.
- CUDA, compute capability 12.0 (mat-vec, tiled kernel):
  - S1_32 MUL_MAT, MUL_MAT_ID and GET_ROWS cases: 405 of 405; with `GGML_CUDA_S1_32_MMQ=0` 403 of 403;
    with `GGML_CUDA_S1_32_STREAM_K=1` 351 of 351; with `GGML_CUDA_MUL_GATHERED=0` 353 of 353
  - `MUL_GATHERED_ROWS` 49 of 49. With the fusion switched off, the 37 cases that expect a fused gather
    fail their counter check, as they must, and the 12 others pass (negative control)
  - whole `test-backend-ops` suite 24,404 of 24,404
  - `test-factored-experts` (both modes), `test-packed-experts` (fully offloaded against the CPU float
    path: NMSE 6.7e-5 to 6.8e-5 at ubatch 1, 8 and 24), `test-factored-model`: pass
- CUDA, compute capability 6.1 (no MMA: mat-vec and the cuBLAS F32 route):
  - S1_32 cases 405 of 405, with the Stream-K switch 351 of 351, with the fusion off 353 of 353;
    `MUL_GATHERED_ROWS` 49 of 49 (negative control as above)
  - whole suite 24,350 of 24,350
  - `test-factored-experts` (both modes), `test-packed-experts` (6.6e-5 at ubatch 1 and 8, 1.7e-12 at 24,
    where the F32 GEMM does not quantize activations), `test-factored-model`: pass
- Model level: `llama-kld-compare` on a packed Granite-3.1-1B-A400M-Instruct (24 layers, ranks 480 and 320) against
  its dense F32 export, 173 WikiText-2 windows of 2,048 tokens, first 64 positions, seven pairs (CPU float,
  CPU Q8_0, GPU dense and packed at micro-batch 512 and 8). Every window's position-0 KLD equals that of the
  same command on the development branch, in all seven pairs. GPU dense against GPU packed: position-0
  median 0.00474 and head median 0.00216 with the tiled kernel, 0.00477 and 0.00214 with mat-vec; for
  scale, the CPU float path against the CPU Q8_0 path gives 0.00805 and 0.00921. The log shows every scale
  gather fused (96 per graph).

After the review of the branch (the changes listed in "Other backends", the scale-gather lines, the bank
completeness check, the refusal tests, the KLD tool's non-finite values), 2026-12-06:

- The Windows CUDA workflow (sm_61 and sm_120 build, CPU ctest 80 of 80) passed on the reviewed head.
  Locally on the new head: CPU `ctest` 80 of 80 (`test-kv-tail` on a second run: it fails about one run in
  five on `main` too), `test-backend-ops -b CPU` 28,702 of 28,702.
- Compute capability 12.0: S1_32 cases 405 of 405, with the fusion off 353 of 353, `MUL_GATHERED_ROWS`
  49 of 49 and the negative control 12 of 49 as required; `test-factored-experts`, `test-packed-experts`,
  `test-factored-model` pass; the KLD check gives the same per-window values as above in all seven pairs and
  still reports every scale gather fused.
- The fork's required regressions, each run with this branch and with `main`: Gemma 4 26B-A4B with its
  historical `gemma4_assistant` draft and mmproj, and Qwen 3.6 35B-A3B with its embedded NextN head and
  mmproj (CPU MoE, Turbo KV, flash attention, context 8192). Four requests at temperature 0: 19 + 23, a
  count to 60, the headline of `tools/mtmd/test-1.jpeg`, and text after the image in the same conversation.
  Both builds give the same answers (42, the count, "MEN WALK ON MOON") and the same accepted drafts
  (Gemma 146 of 146 and 100 of 100 in the two long answers, Qwen 138 of 162 and 94 of 110), at the same
  generation speed within run-to-run spread; neither server prints an S1_32 line.
- aarch64: the ggml and llama libraries and the S1_32 tests compile for Windows on ARM (clang), and the
  S1_32 dot products resolve to the generic code there; nothing was linked or run on that architecture.

## Not verified

- Compute capability 7.5-9.0 (the tiled kernel's Ampere configuration) and every non-NVIDIA backend (none of
  them was built here: the Metal, Vulkan and SYCL checks above were read, not compiled).
- Non-x86 CPUs: aarch64 compiles (see Validation); powerpc, loongarch, riscv, s390x and wasm were not
  compiled (their `arch-fallback.h` blocks carry the same two names as aarch64's).
- Expert offload to the host (`--n-cpu-moe`, `GGML_SCHED_PREFETCH_EXPERTS`) with packed layers.
- Speed: measured during development against Q4_K and IQ1_S experts on cc 12.0 (prompt processing below
  Q4_K, generation above it), not repeated on this branch.

## Provenance

Developed on `int/stage3-qwen` (with `feat/packed-factor-experts` and `feat/packed-qwen`) in 36 commits,
including work-in-progress states that were fixed later (a batched CUDA path that was wrong in full models
until the F32 compute type; a fusion that deferred work until it was made to fall back instead). Brought to
`main` as logical commits with the same end result, each naming the commits it derives from. The differences
from `int/stage3-qwen` are comments (references to notes outside this repository removed, one test comment
moved, the enum comment above) and this note; everything else on that branch that is not part of the
packed experts was already on `main` or is `main`'s newer version.

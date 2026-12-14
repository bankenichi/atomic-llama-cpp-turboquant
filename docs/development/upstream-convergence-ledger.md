# Upstream convergence ledger

This ledger tracks the semantic disposition of owner-relevant behavior during
the 2026-08 upstream and Prism convergence. `Pending` means that a similarly
named upstream feature has not yet been proven equivalent.

| Capability | Current fork source | Upstream observation at `9a286ac` | Decision/status | Required proof |
|---|---|---|---|---|
| Gemma 4 assistant architecture | `src/models/gemma4-assistant.cpp`, MTP code and `MTP.md` | Upstream has a dedicated `LLM_ARCH_GEMMA4_ASSISTANT` model and synchronous `draft-mtp` context | Adopted upstream architecture while retaining the legacy raw-prefix and tensor-name adapter; exact fixture validated | Exact assistant loads; text and image-conditioned turns draft; acceptance/rollback; no output-epilogue crash |
| MTP with CPU-offloaded MoE | `src/llama-model.cpp`, `src/llama-context.cpp` | Upstream moved MTP into a separate draft context | Augment: force `cparams.op_offload = false` for MTP draft contexts | `--n-cpu-moe` with MTP completes prefill and generation |
| Media-aware MTP/NextN | `common/speculative.cpp`, server policy coordinator | Upstream provides the target-feature MTP driver; Atomic previously distinguished loaded mmproj from real media at `ead60fb4f` | Local adaptation: process architecture-defined target hidden rows and preserve/reuse the post-media boundary | Gemma assistant and Qwen embedded NextN accept drafts during image answers and retained-image follow-ups |
| Media-aware EAGLE3 | upstream EAGLE3 plus Atomic compact-position adaptation | Upstream EAGLE3 skips embedding batches | Local adaptation: retain the final target-derived image feature at a compact private boundary and roll back provisional KV in that domain | Gemma 4 EAGLE3 accepts multi-token drafts during image answers and cached full-history follow-ups |
| Media-aware draft-simple and n-grams | `common/speculative.cpp` | Upstream standalone draft cannot decode a foreign mmproj embedding; n-grams have no model KV | Local adaptation: compact text projection for draft-simple; explicit stateless policy for all n-grams | draft-simple and every maintained n-gram mode complete image/full-history requests; useful fixtures record accepted drafts |
| Qwen NextN | `common/speculative.cpp`, Qwen model overrides | Upstream has synchronous multi-step MTP/NextN staging and integrated Qwen 3.5 graph implementations | Adopt upstream synchronous implementation; audit the legacy opt-in async mode separately | Multi-step drafts up to configured maximum; optional async remains isolated |
| Paired NextN context shift | `llama_context_nextn_seq_rm`, server shift paths | Not yet proven upstream-equivalent | Reimplement centrally if upstream lacks it | Target/draft positions equal after remove, shift, cache relocation, reprefill |
| Vision-aware context shift | server token/media helpers and KV cache | Not found under the local helper names upstream | Reimplement on modern server APIs | Image boundaries never split; shiftable and reprefill paths are transactional |
| Template `media_marker` fallback | `common/chat.cpp` | Upstream recognizes `media_marker`; exact neither-capability fallback not yet proven | Pending focused diff/test | One image produces one marker with the failing Gemma 4 coder template |
| TurboQuant KV | `ggml` CPU and CUDA (HIP compiles the CUDA sources), llama graph/cache; Metal and Vulkan have only the `TURBO_WHT` op | No upstream TurboQuant types | Reimplemented on the current graph/cache APIs for CPU and CUDA; CUDA exact-model and vision-shift acceptance pass. Per backend (corrected 2026-12; this row used to say CPU/CUDA/Metal/Vulkan/HIP): CPU: type traits, SET_ROWS, `TURBO_WHT`. CUDA: SET_ROWS, dequantize, the FlashAttention vec instances for turbo2/3/4 K and V (with F16 and Q8_0), `TURBO_WHT`. HIP: the CUDA sources less the D=640 tile instance; not built or run by the fork. Metal, Vulkan: `TURBO_WHT` only; their TurboQuant KV paths were lost in the 2026-08-21 merge (see "Losses of the 2026-08-21 merge" below) | CUDA SET_ROWS 3/3; WHT 6/6; exact combined server pass |
| TQ3/TQ4 weights | `ggml` CPU and CUDA (HIP compiles the CUDA sources), quantizer, gguf-py; not Metal or Vulkan | No upstream TQ3/TQ4 types | Private type registration and CPU traits with non-colliding runtime IDs. The 2026-08-21 merge also dropped the CUDA dispatch, the quantizer's `ggml_quantize_chunk` cases, the CPU element-wise cases, the gguf-py names and the backend-op tests; all restored in 2026-12 (below). CUDA now: MUL_MAT through `mmvq-tq.cu` up to 8 columns, above that TQ4_1S through its F16 scratch and cuBLAS, other shapes and F32 or BF16 accumulation requests through the cuBLAS path; F32 activations only; MUL_MAT_ID expert by expert; GET_ROWS. Metal and Vulkan: none. Speed and memory differ from the pre-loss default: before the merge TQ4_1S was converted to Q8_0 at load unless `GGML_TQ_NATIVE=1` (native prefill was "2x slower" in that code's comment); now it stays TQ4_1S, so VRAM is lower and prompt processing takes the native path, which dequantizes the whole weight to an F16 scratch on every product above 8 columns (about 1 GB for a 2048 x 248k output matrix). TQ3_1S dequantizes with a per-thread 32-point WHT (no warp-cooperative dequantizer), also for GET_ROWS and the BF16 cases. Correct, slow; not measured | `test-backend-ops` TQ cases against the CPU (MUL_MAT incl. the Gemma-4-size grid, broadcast, permuted, F32 and BF16 accumulation; MUL_MAT_ID incl. a broadcast src1; GET_ROWS incl. batched and viewed rows) and the GPU gate (`--required-support docs/development/fork-gpu-support.tsv`): CUDA run pending. No SET_ROWS test: no backend of the fork writes TQ4_1S rows |
| Expert prefetch overlap | `ggml/src/ggml-backend.cpp` | Environment gate not present upstream | Reimplement on current scheduler | Default unchanged; opt-in overlaps transfers and preserves output |
| mmap host registration | `src/llama-mmap.*`, model loader | Upstream exposes the CUDA registration proc but does not wire retained mmap ranges into it | Augment: restored loader wiring and Windows page-aligned registration | Windows mmap pages register/unregister only when opted in |
| MSVC ASM_MASM fix | `ggml/CMakeLists.txt` | Current upstream build configures successfully with VS/v143 and CUDA. Upstream added `cmake_policy(SET CMP0194 NEW)` before `project("ggml" C CXX ASM)` in `acc37a42e` (#21630, 2026-04-14) and removed it in `09b4efa95` (#21934, 2026-04-19) because it made CMake prefer the MinGW toolchain for ASM and broke MSVC builds. The fork had merged that block and added an MSVC `ASM_MASM` branch of `project()` beside it (`aa1ccc1ae`, 2026-06-15) before it merged the removal; the 2026-08-21 merge took upstream's version of the file, which has neither | Not carried since the 2026-08-21 merge (this row said "retained" until 2026-12). Checked 2026-12: the current tree configures with the Visual Studio 18 2026 generator and CMake 4.4 without it; CMake prints the CMP0194 developer warning ("MSVC is not an assembler for language ASM") and takes `cl.exe`; no assembly source is built on Windows. The guard (`cmake_policy(SET CMP0194 NEW)`, `project("ggml" C CXX ASM_MASM)` under MSVC) is needed again only if CMake stops accepting `cl.exe` for `ASM` | Visual Studio generator configure (CPU backend): passes with the warning |
| OpenSSL const fix | `vendor/cpp-httplib/httplib.cpp` | The converged build uses static BoringSSL and the modern vendor tree | Existing compatibility change retained; full TLS tool build passed | Full tool build with configured TLS backend |
| Windows CUDA release | `.github/workflows/windows-cuda.yml` | Upstream has many workflows | Keep a single workflow (the repository is public) and forward-port commands; since 2026-11-29 a CUDA 12.8 artifact for `sm_61` + `sm_120` (no GitHub release) | Main tools, `sm_61` + `sm_120`, BoringSSL, DLL dependency check |
| Expert mmap/prefetch docs | development docs | No direct upstream equivalent | Preserve and update | Commands and gates match final code |
| Gemma 4 12B encoder-free vision | model/converter/mtmd changes | Upstream vision evolved substantially | Pending exact artifact test | Existing 12B target and corrected mmproj load and infer |
| Context shift with all KV types | server plus `llama-kv-cache.cpp` | Upstream context code changed | Reimplement required semantics | f16/q8 in-place; Turbo/non-shiftable reprefill; media-safe behavior |

## External compatibility additions

| Capability | Source | Status | Required proof |
|---|---|---|---|
| Upstream group-64 `Q2_0` type 42 | upstream | Merged unchanged; CUDA backend operation matrix passes | Standard upstream Q2 model loads and backend tests pass |
| Modern Prism group-128 type 142 | Prism modern branch | Integrated across CPU/CUDA quantization and matrix paths | CUDA backend tests and exact group-128 target inference pass |
| Legacy Bonsai group-128 type 42 | exact HF files / Prism legacy branch | Physical-layout preflight normalizes coherent legacy files before allocation | Exact target loads without rewrite; ambiguous/mixed encodings reject |
| Modern upstream DSpark | upstream | Merged; sidecar loader opens the computed draft path | Current DFlash/DSpark tests and loader behavior retained |
| Legacy Bonsai `dspark` | Prism legacy branch | Compatibility adapter integrated through the current DSpark runtime | Exact Q4_1 sidecar loads and produces accepted drafts |
| Bonsai vision + DFlash/DSpark | exact HF target, mmproj, and Prism sidecar | Integrated with M-RoPE-aware target-feature pooling instead of a request-wide media veto | Exact image answer and retained-image follow-up accept DFlash/DSpark drafts; target-only vision remains intact |

Rows are updated in the same commits that make or verify the associated decision.

## Upstream parity checkpoint

The pinned upstream merge was configured in a fresh `build-convergence` tree with
VS/v143, CUDA, and `sm_120a`. The complete tool suite, including `llama-server`
and all `mtmd` adapters, built successfully. CTest passed 46/46 tests; notably,
the full CUDA backend-operation matrix and refreshed quant-type selection tests
both pass, improving on the pre-convergence baseline. The exact Bonsai base,
DSpark sidecar, and mmproj subsequently passed focused target-only, speculative,
vision, and transactional context-shift proofs. See
[`bonsai-dspark-turboquant.md`](bonsai-dspark-turboquant.md) for artifacts,
hashes, commands, and the final acceptance matrix.

## 2026-11 convergence (upstream `f4f6f2e7d`, Prism `d12ca13bb`)

Details, merge points and validation: [`upstream-convergence-2026-11.md`](upstream-convergence-2026-11.md).

| Capability | Upstream observation at `f4f6f2e7d` | Decision/status | Proof |
|---|---|---|---|
| Private GGUF type IDs | Upstream claims raw 43 (`F8_E4M3`) | Adopt upstream 43; normalize only legacy 45/46; reject 44 | `test-gguf` raw 43/45/46/44 cases |
| Prism `Q2_0_G128` | Prism renamed it `PQ2_0` (same ID 142, same layout) | Adopt Prism's name; legacy raw 42 detection unchanged | `test-backend-ops` PQ2_0 cases; Bonsai acceptance |
| DFlash family | Split into per-head model files and speculative subclasses (#32016) | Model side adopts upstream's split with fork/Prism features re-applied; speculative side keeps the fork driver for every head | `test-dspark-legacy`, `test-dspark-logsnr-meta`, Bonsai acceptance |
| DFlash/MTP device features | Target hidden rows read from device buffers (#31506, #31927) | Not adopted for the fork drivers (performance only; host path kept upstream) | — |
| Server prompt cache | Moved to `server-slot-sched` with shared immutable checkpoints (#32154) | Fork coherence rules (main/draft/spec payload, `draft_synchronized`) ported | `test-server-spec-state` |
| KV rotation | Per-layer device rotation matrices (#31073) | Adopted; Prism's ARC-LAB `attn_rot_dev` copies removed | `test-llama-context` rot column |
| CUDA MMA FlashAttention | Head sizes 40/72, K/V rotation, `kv_rows` | Combined with Prism in-place quantized K/V and the run-time `V_is_K_view` selector; quantized path skipped with `kv_rows` | `test-backend-ops -b CUDA0` |
| Few-row MMQ | New for batch 2-24 and `MUL_MAT_ID` | Adopted; disabled under `GGML_CUDA_BATCH_INVARIANT` | `test-backend-ops -b CUDA0` |
| Prism fused MoE weighted reduction | — (Prism only) | Kept; aliased inputs fall back to the unfused path | `test-moe-weighted-reduce` 48/48 |
| Recurrent state zeroing | `build_rs` fills instead of scaling by 0 (#31913) | Same change applied to Prism's rows-path cache view | `test-llama-context` qwen35 rollback/replay |
| DSpark auto-detection | Upstream reports `draft-dflash` for every DFlash head | Fork still reports `draft-dspark` for Markov heads (requirement 8) | `test-dspark-legacy` |

## 2026-12 convergence (upstream `4f96610ea`)

Details, decisions and validation: [`upstream-convergence-2026-12.md`](upstream-convergence-2026-12.md).

| Capability | Upstream observation at `4f96610ea` | Decision/status | Proof |
|---|---|---|---|
| Exact KV tail (`--kv-tail`) | Indexed attention bias takes `FLASH_ATTN_EXT` `src[6]`/`src[7]` (#32740, #33178) | Tail moved to `src[8]`/`src[9]` behind helpers; tail and bias refused together; start-up refusal checks follow (`660a862d5`) | `test-kv-tail` (CPU, `--gpu`), `test-backend-ops` `n_tail=` 302/302 |
| Prism in-place Q4_0/Q8_0 FA | MMA kernel templated on K/V types, F16 loader moved (#32901) | Kept as a one-byte K/V storage type with Prism's loader; F16 through upstream's | `test-backend-ops -b CUDA0` whole suite |
| GDN rollback | Replay of the kept tokens (`ggml_gated_delta_net_ext`, #31669) | Upstream's replay is the graph path; Prism's ARC-LAB replay and the rows mode leave the graphs; raw gates (op param 3) only without replay | `GATED_DELTA_NET` 132/132; Qwen 3.6 / Qwen4 MTP acceptance |
| Fork CUDA GDN kernels | Upstream kernel with replay | Fork kernels kept; replay ops use upstream's kernel or replay into scratch first | as above |
| CUDA fusions | Moved to `fusion.cu` (#33087) | Fork fusions re-applied there, helpers exported to the evaluator | whole suite; `S1_32` gathered cases 49/49 |
| Weight scales | `<name>.scale` attached automatically; `*_s` fields removed (#32669, #28898) | Fork graphs ported; binary-factor bank scales excluded (`TENSOR_NO_SCALE`, own buffer rule) | `test-factored-model`, `test-packed-experts` |
| Media markers | Server finds markers only in parts marked as media | Text-search fallback when a template drops the mark (`6d01b79c3`) | Qwen 3.6 image request |
| MTP from a separate qwen4exp head | Upstream MTP graph for qwen4exp | Draft context keeps the target's `n_rs_seq`; unallocated replay inputs skipped (`baffa141e`) | Qwen4-35B-A3B + MTP GGUF: 143/152 drafts |
| Speculative driver | Inkling 2 DSpark Markov context (own subclass) | Fork driver kept; not adopted | CTest speculative tests |
| Qwen4 (`qwen4` pre-tokenizer, template) | #33626 | Adopted | Qwen4-35B-A3B loads and answers (main cannot) |
| Vision context shift, reprefill with a retained image | `mtmd_batch` finds encoded chunks by address | Broken before this merge (also on `main`): the reprefill encoded the task's chunk, not the replayed clone's. Fixed in `fc338e841` | Bonsai + DSpark, Gemma Turbo + assistant, Qwen 3.6 Turbo + NextN at context 1024 with an image (review round) |
| L8V GDN verify kernel (`GGML_CUDA_GDN_L8`) | Replay keeps one state (`K = 1`) | Unreachable from the graphs (needs `K > 1` snapshot slots); marked in code and docs, kept for `test-backend-ops` | `GATED_DELTA_NET` 132/132 (RTX 5080, GTX 1080) |
| SYCL delta-net replay | Upstream replay op, no SYCL kernel | SYCL refuses it (CPU fallback, logged once); doc updated; not built here | none (no SYCL device) |
| CUDA GDN conv chain fusion | `build_rs` reads recurrent states in place (a cache view) when there are no rollback snapshots | The fork's matcher took only the gathered state, so a decode without a drafter lost the fused chain (Bonsai 1.3 % slower); it now also takes the view (`4d5a18341`, follow-ups) | `GDN_CONV_CHAIN` incl. in-place cases (CPU, RTX 5080, GTX 1080); Bonsai at or above `main` in three interleaved rounds |
| Vision context shift regression tests | - | `test_ctx_shift_vision.py` (reprefill keeps the image; draft size by cells), failing at `37e4b8d8e` (`faca60eb4`, follow-ups) | server pytest on the CPU |
| GDN conv chain fusion observability | - | Fusion counters and an on/off override (CUDA registry proc addresses); every `GDN_CONV_CHAIN` case checks them; negative forms (two sequences, offset view, the rollback-snapshot view); `test-gdn-conv-fusion` compares fused and unfused bit for bit (`a1f302530`, `fa59422fc`, review round 3) | `GDN_CONV_CHAIN` 47/47 fused and unfused, `test-gdn-conv-fusion` 19/19 (GTX 1080; RTX 5080 in the round note) |
| Qwen3.6 MTP next-step state | - | `qwen35moe` `graph_mtp` publishes the output rows' `h_nextn` under masked extraction, as `qwen35`/`qwen4exp` (`18f2597f4`) | `test-mtp-nextn-rows` (fails before, passes after) |
| Device memory placed in shared system memory (Windows) | - | A warning when a device allocation larger than the free memory does not lower it (the driver's sysmem fallback): the cause of the bimodal MTP draft speed (`b43ea1ad1`, `23a42a74a`; [`flash-next-runtime-2612.md`](flash-next-runtime-2612.md)) | VRAM held before the server: slow drafts and the warning; 8k context: fast |
| Default CPU threads | One thread per physical core of the machine | Only the cores in the process affinity mask (Windows); `-td`/`-tbd` also for an embedded MTP draft (`0b9d7a5f5`) | 24 / 8 / 2 threads unrestricted / 16 P-core CPUs / `0xF` |
| Streamed n-gram table (qwen4exp) | Upstream `--lazy-mode on/auto`: the table mapped, its touched pages accumulate in the working set beside the host experts | `--lazy-mode stream`: rows read from the file with explicit unbuffered reads through a bounded LRU row cache, a per-graph stage in the table's place keeps the gather's placement and kernel; the other weights loaded into memory unless `--load-mode` is given (`377550c15`, `fc627a066`; review round `6c5a2c66d`, `b9090d5a3`; [`lazy-stream.md`](lazy-stream.md)) | `test-lazy-stream`: logits and n-gram embeddings byte-identical to the mapped table (F32 at the end of the file, IQ4_NL in its own shard; no cache, few-row cache, 1/16 threads, two contexts at once), a negated-table control, the memory-fit load; `test-tensor-stream`: the reader on a 20.7 MB file of known rows (merged reads, end of file, LRU, two threads, the stage's remap) |
| Draft length per verify window | Upstream: a fixed `--spec-draft-n-max` (with the `--spec-draft-p-min` confidence stop) | `--spec-draft-auto` (server, off by default): a per-slot controller picks the length of every window from measured cumulative acceptance per position, the drafter's early stops, the verify time per width and the draft time per step; acceptance per request blended with the slot's history and a CUSUM shift test within a request (round 2 and its review); a cold slot at 1, each request at the slot's best well-measured width; settled-window costs pooled across widths (a monotone line as the prior, each width shrunk to its own samples) and moves that must beat their uncertainty plus the measured switch penalty (round 3); shadow drafts (one token more drafted than verified) for the next position's acceptance, probe blocks for a neighbour's time, cost regime detection (`61ad08dfb`, `8b45236aa`; round 2 `c505068ca`, `66b15305b`, review fixes `3eef30718`, `19cdd53a7`; round 3 `8aef94dd4`, `a76398f32`, review fixes `820d32c92`; round 4 `da5a71b1d`, review fixes `22b3dd57e`: the quit rule with bursts across requests where a shadow draft is dear, width 0 timed on target-only windows, a draft-simple model left behind in windows without a draft call and caught up before the next draft; [`spec-auto-and-stream-prefetch.md`](spec-auto-and-stream-prefetch.md)) | `test-spec-auto`: synthetic traces with known optima (host-bound 1, flat 3-4, low acceptance 0, block drafter the cap, p-min stops, no shadow drafts, regime changes both ways), the chosen lengths >= 98 % of the best fixed length's rate; a replay of 24 measured requests per slot (32 seeds) with GPU-like costs (noise, outliers, slower windows after a width change): 99.0 % of the best fixed length on the host-RAM model, 98.0 % all on the card (target 98.5 %, missed; to be decided on the GPU); shift, rebuild-outlier, start-width and width-0 tests. Server: tokens equal the no-draft run's (greedy, seeded sample-and-match). GPU: round 1 97.5 / 94.8 % on the host-RAM model; round 2 96.2 / 98.3 % there, 91.4 / 91.8 / 92.4 % on the card; round 3 on small draft-model pairs 99.5-99.8 % where drafting wins, 78-81 % of no draft where it does not; round 4 replay 96.5 / 95.3 % of no draft there, 98.6 % where it wins; round 4 GPU pending |
| Streamed table read ahead (qwen4exp) | - | A prompt's next ubatch's rows are predicted (`get_ubatch_next`, `prefetch_streamed`) and read into the row cache by the stream's own thread while the current ubatch computes; `LLAMA_LAZY_STREAM_PREFETCH=0` turns it off (`4c3195589`) | `test-lazy-stream`: every row read ahead is used, logits and n-gram embeddings byte-identical with and without; cold prompt speed on a GPU pending |

## Losses of the 2026-08-21 merge

An audit of every first-parent merge of `main` (2026-12, from git objects: identifier counts per file before and
after each merge) found fork code that the upstream merge `dce2c2b08` dropped with no record. Nothing failed: the
CUDA backend declined the TQ ops, the scheduler ran them on the CPU, and `test-backend-ops` had no TQ case, so it
reported them as not supported. In the later merges the drops it found were renames, moves or documented decisions
(a few of them inferred, not traced).

Restored on the CPU, CUDA and tooling paths (2026-12, `fix/aug-merge-losses`):

| What | Where | Note |
|---|---|---|
| TQ3_1S / TQ4_1S CUDA dispatch: MUL_MAT, MUL_MAT_ID, GET_ROWS, `supports_op` | `ggml-cuda.cu`, `mmvq.cu`, `getrows.cu`, `convert.cu` (BF16 dequantize cases added for the cuBLAS path) | `mmvq-tq.cu/.cuh` were in the tree, compiled and never called. MUL_MAT_ID runs expert by expert and so keeps CUDA graphs off, as the dropped exemption did |
| `ggml_quantize_chunk` cases for TQ3_1S / TQ4_1S | `ggml.c` | quantizing to these types aborted |
| TQ cases in the CPU element-wise ops (add, add1, acc, out_prod, set, get_rows, clamp) | `ggml-cpu/ops.cpp` | |
| The TQ backend-op tests (the TQ4_1S MUL_MAT grid at Gemma-4 sizes, F32 activations) and new MUL_MAT, MUL_MAT_ID, GET_ROWS cases for both types, one or more for each dispatch branch | `tests/test-backend-ops.cpp` | `test_set_rows_tq4_1s` is not restored (below) |
| The type and file-type names (`TQ3_1S`, `TQ4_1S`, `TURBO2_0`..`TURBO4_0`) with the current IDs | `gguf-py/gguf/constants.py` | the Python tooling could not name them |

Not restored:

- The load-time TQ4_1S to Q8_0 conversion (`GGML_TQ_NATIVE`, `ggml_tq_convert_q8`), on purpose. It changed a
  tensor's type at allocation and converted in a whole-tensor `set_tensor`; the current loader also uploads per slice,
  asynchronously and through `set_tensor_n`, which it did not cover, so it could leave Q8_0-typed tensors holding
  TQ4_1S bytes. The native path runs without it. Its cost: see the "TQ3/TQ4 weights" row above (prefill speed).
- `test_set_rows_tq4_1s`: no backend of the fork writes TQ4_1S rows (CUDA's SET_ROWS never had the type, before the
  merge either; the Vulkan pipeline is gone), so on CUDA it could only print "not supported", and on the CPU it would
  compare the CPU with itself.
- Metal: the TurboQuant KV paths (SET_ROWS, FlashAttention dequantize, TurboFlash, `TURBO_SPARSE_V`,
  `TURBO_PROFILE_MODE`, `TURBO_USE_4MAG`), the TQ weight kernels (`N_R0_TQ3_1S`, `N_R0_TQ4_1S`,
  `kernel_tq3_rotate_act`, `mul_mm_tq_rotated`) and the experiment switches (`TURBO_FLASH`, `TURBO_FORCE_NONVEC`,
  `TURBO_FORCE_4MAG`, `FC_TURBO_FLASH_P1/P2`). Only `TURBO_WHT` remains.
- Vulkan: the pipelines `dequant_tq4_1s`, `mul_mat_vec_tq4_1s`, `cpy_tq4_1s_f32`, `set_rows_tq4_1s`,
  `get_rows_turbo3_0`, `dequant_turbo3_0`, `cpy_turbo3_0_f32`, `set_rows_turbo3_0`. Only `TURBO_WHT` remains.

The fork has no Metal or Vulkan device to build and run them on, so it does not restore code it cannot test. Their
`supports_op` cases are gone with them, so on those backends the scheduler should place these ops on the CPU
(read from the sources, not run).

Files nothing uses: the Vulkan shaders `dequant_tq4_1s.comp`, `mul_mat_vec_tq4_1s.comp` and `dequant_turbo3_0.comp`
(not in the shader generator's list since the merge); `ggml/src/ggml-metal/turbo-matrices.h` (no includer, before
the merge either); `src/turbo-rotation-data-32.h` (no includer; left from the group-32 rotation experiment, which
failed).

### Review of the restore (Claude Sonnet 5.5, 2026-12-13)

The review of `1e503c086` is in `docs/development/reviews/2026-12-aug-merge-losses--claude-sonnet-5.5.md`. What was done
with each finding:

| Finding | Done |
|---|---|
| B1: F16 activations for TQ were claimed but declined earlier in `supports_op`, so 124 F16 cases only printed "not supported" | Before the merge the same guard came first, so F16 activations never ran for TQ. The TQ case now claims F32 only, and the F16 cases are gone (the Gemma-4 grid and the TQ loop) |
| B2: no test fails when a dispatch is lost; `AGENTS.md` item 13 said otherwise | `test-backend-ops --required-support <list>`: a case of a listed op and types that the backend declines fails. The list is `docs/development/fork-gpu-support.tsv`, seeded from the inventory's CUDA claims; three ctest cases check the mode on the CPU. The CUDA run of the list is the GPU gate named in `AGENTS.md` beside the hook check; its first run is pending. Item 13 corrected |
| R1: the TQ4_1S F16 GEMM above 8 columns ignored an F32 accumulation request | Not honoured before the merge either. An F32 or BF16 request now takes ggml-cuda's cuBLAS path, which honours it; two test cases per type |
| R2: `GGML_CUDA_BATCH_INVARIANT` | Holds without a switch: its contract is 1 to 8 columns, and the fused TQ kernels compute each column alone, in the same order, in every width's instantiation. 9 columns and more may differ from 8, as for every type. Comment at the dispatch |
| R3: prefill speed and VRAM against the pre-loss default | Stated in the "TQ3/TQ4 weights" row; not measured (no TQ model on disk) |
| R4: MUL_MAT_ID syncs and no CUDA graphs | As before the merge; stated in the row. Unchanged |
| R5: dispatch branches without a test | Cases added: broadcast src1 (`cublasGemmBatchedEx`), permuted src0 and src1, a weight whose rows are a view (not contiguously allocated: the `_nc` converters), F32 and BF16 accumulation (the cuBLAS path with the F32 and BF16 converters, contiguous and on the view), MUL_MAT_ID with one src1 row for all experts, GET_ROWS with batched rows and with a view. The branch-to-case list is in the commit message. Each restored branch has a case; on CUDA they run only in the pending GPU batch |
| R6: `test_set_rows_tq4_1s` cannot run on any backend | Removed, with its hook row; listed under "Not restored" |
| R7: gguf-py could not read the legacy raw ids 45 / 46 that the C++ loader accepts | `gguf_reader.py` maps them as `gguf_normalize_legacy_private_type` does (45, 46 only); a test reads a file with each id. The old file-type values 43 / 44 are metadata only (the loader names them "unknown"; reading is unaffected) |
| N1: stale comments and dead code in `mmvq-tq.cu` / `.cuh` | Comments corrected; the unused Q8_0 conversion kernel, its declaration, the unused single-token alias and the unreachable loop for more than 8 columns removed; the width is asserted |
| N2: this ledger said upstream never had the guard | Corrected in the "MSVC ASM_MASM fix" row and in the inventory |
| N3: the `ggml_quantize_chunk` check does not cover every type | Comment says which types it covers |
| N4: `mmvq.cu` spelled the two types out | Uses `ggml_cuda_is_tq_weight` |
| `ggml-common.h`: the `block_turbo2_0` comment says 10 bytes (it is 34) | Not changed in this branch: the header is included by every CUDA object, and a comment fix would rebuild all of them; it goes with the next change to that header |

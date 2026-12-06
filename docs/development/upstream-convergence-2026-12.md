# Upstream convergence, 2026-12

Status: **for owner review**. Merged, built (CPU, CUDA `sm_120a` and `sm_61`), tested; see [Validation](#validation)
and [Not verified](#not-verified). Branch `integration/upstream-2026-12`; `main` was not moved.

Written by an AI agent (Claude Opus 5.5). Method and format follow
[`upstream-convergence-2026-11.md`](upstream-convergence-2026-11.md); the capability rows are in
[`upstream-convergence-ledger.md`](upstream-convergence-ledger.md).

## Branches and tips

| Item | Value |
|---|---|
| Starting point | `main` = `37e4b8d8e` |
| Backup | tag `backup/pre-upstream-convergence-20261206` = `37e4b8d8e` (published before the push) |
| Work branch | `integration/upstream-2026-12` |
| Upstream tip merged | `4f96610ea3b7f35e27e16664dd5f3ece21cde843` (2026-12-06, "vulkan : support strided F32 inputs for OUT_PROD (#33538)") |
| Merge base | `f4f6f2e7d` (the 2026-11 convergence) |
| Distance | 380 upstream commits, 784 fork commits |
| Merge commit | `eb83ed72a` (95 conflicted files: 27 modify/delete, 68 content) |
| Fixes after the merge | `6d01b79c3` (server media markers), `baffa141e` (replay inputs of MTP graphs), `660a862d5` (KV tail check), see [Fixes found by the tests](#fixes-found-by-the-tests) |

One real merge commit; upstream history and authorship arrive intact. Build fixes that the merge itself needed
(scale arguments, renamed fields, MSVC) are part of the merge commit, since the merge does not compile without them.

Type ids (AGENTS.md requirement 7): upstream's `ggml_type` enum is unchanged since the last convergence and ends at
43 (`F8_E4M3`, upstream `GGML_TYPE_COUNT` 44); it does not reach Prism's 142-145 or the fork's 240-245 (TurboQuant
KV 240-242, TQ3/TQ4 weights 243/244, `S1_32` 245). The fork's `GGML_TYPE_COUNT` stays 246. `Q2_0` (42) is upstream's.

## Conflicts and decisions

### Repository files

- `.github/` workflows and actions, `CODEOWNERS`, `CONTRIBUTING.md`, `flake.nix` (modify/delete): the fork's
  deletions are kept. Upstream's new `ci-self-hosted-hrx.yml` is not taken: the public fork keeps a single workflow
  (`windows-cuda.yml`).
- `AGENTS.md`, `docs/build.md`: the fork's files. Upstream's `AGENTS.md` is its contributor policy.
- `scripts/ui-assets.cmake`: upstream's (the same split as the fork's).

### Flash attention (ggml, CPU, CUDA)

- **Sources of `FLASH_ATTN_EXT`.** Upstream added an indexed attention bias in `src[6]`/`src[7]` (#32740, #33178,
  #33063). The fork's exact KV tail used the same slots. Decision: the bias keeps `src[6]`/`src[7]`; the tail moves to
  `src[8]`/`src[9]` (`ggml_flash_attn_ext_add_tail`, helpers `ggml_flash_attn_ext_has_tail`/`_k_tail`/`_v_tail` in
  `ggml-impl.h`). A tail and a bias on one op are refused in both setters and by the CUDA support check. Every reader
  of the tail (CPU kernel, CUDA dispatch and support check, the scheduler's refusal for other backends, the start-up
  checks in `llama-context.cpp`) goes through the new slots; the last of these was missed in the merge and fixed in
  `660a862d5`.
- **MMA kernel (`fattn-mma-f16.cuh`).** Upstream templated the kernel on `type_K`/`type_V` and moved the F16 tile
  loader to `fattn-common.cuh` (#32901). Prism's in-place Q4_0/Q8_0 K/V (no F16 copy of the cache) is kept on top:
  `ggml_cuda_fattn_kv_dtype` maps Q4_0/Q8_0 to a one-byte storage type `fattn_kv_q_bytes<type>` (byte strides), and
  `fattn_kv_type_of<T_K>` selects Prism's dequantizing loader for it and upstream's loader for F16. The run-time
  `V_is_K_view` selection and the instance list follow `type_K`/`type_V`. `DECL_FATTN_MMA_F16_CASE_KV` instantiates
  `<DKQ, DV, ncols1, ncols2, type, type>`.
- **`fattn.cu`.** Upstream's consistent `ncols2` (#32626) with the fork's GQA-6 rule (`ncols2 = 2` from 64 queries)
  inside `get_ncols2`; the in-place Q4_0/Q8_0 dispatch for head sizes 128/256 goes through
  `switch_ncols2<D, D, Q, Q>`; upstream's bias routing to the vec/tile kernels is kept.
- **vec/tile kernels.** The fork's tail parts (unnormalised partial results, `dst_meta`) are kept with upstream's
  `fattn_normalize`; the mask row stride of the tail stays inside upstream's `!bias_indexed` branch.
- **Instances.** Upstream's `ggml_cuda_fattn_instances` (per K/V combination) with the fork's `pq2_0m` type; Prism's
  Q4_0/Q8_0 MMA instances and the 640/512 tile instance are globbed explicitly; HIP/MUSA filter them out as before.

### Gated DeltaNet

- **Replay.** Upstream replaces the rollback copies of recurrent states by a replay of the kept tokens
  (`ggml_gated_delta_net_ext`, #31669): `src[6..9]` hold the pending k/v/gates and the replay counts, op params 1-2
  hold `n_pend` and `keep`, and the memory keeps one state plus the inputs of the last ubatch (`cparams.rs_replay`).
  The fork had its own replay (Prism's ARC-LAB path, `s_rpl_*` graph inputs) and a rows mode (`src[6]` = state rows).
  Decision: upstream's replay is the graph path. The fork's flags move to op params 3 (raw gates) and 4 (rows), read
  through `ggml_gated_delta_net_has_raw_gates`/`_is_rows`/`_has_replay`. Raw gates and replay are never combined
  (asserted); the qwen35 graphs turn raw gates off when `rs_replay` is on.
- **CUDA (`gated_delta_net.cu`).** The fork's kernels stay (raw gates, L8P/L8V, precomputed exp, fused state gather).
  Upstream's replay kernel is added beside them (`gated_delta_net_rep_cuda`). A replay op with `keep` (a verify batch
  of at most `n_pend` tokens) or with fused input stores runs upstream's kernel for all tokens; otherwise the pending
  tokens are replayed into a scratch state and the fork's kernels run the new tokens from it
  (`GGML_CUDA_GDN_REPLAY_SPLIT=0` forces upstream's kernel). The fused state gather refuses replay nodes. Rows mode is
  refused by `supports_op`.
- **Graphs.** `delta-net-base.cpp`, `models.h`, `llama-memory-recurrent.*` and `build_rs` are upstream's, with the raw
  gates in `build_delta_net`, the fork's M-RoPE continuity helper and the snapshot-mode `seq_cp` copy re-applied. The
  rows-mode reads, the ARC-LAB replay inputs and the fork's single-slot direct gather shortcut in `build_rs` are gone
  (upstream reads states in place, #30139).
- **Metal** takes upstream's GDN kernel, encoder and pipeline (with replay); the fork's Metal raw-gate/rows/write-rows
  variants are dropped and refused by `supports_op`. **SYCL** keeps the fork's file (ARC-LAB kernels) and refuses
  rows, raw gates and replay ops, which then run on the CPU. Neither backend was built here.

### CUDA, other

- **Fusion** moved to `fusion.cu` (#33087). The fork's fusions (S1_32 gathered experts, FWHT, Turbo WHT, MoE reduce,
  tail fusions, mat-vec pairs) are re-applied there hunk by hunk; the helpers the graph evaluator in `ggml-cuda.cu`
  still calls are exported through `fusion.cuh`. The `expert_scale -> src[1]` allocation dependency is re-applied in
  `ggml_cuda_fusion_add_alloc_deps`.
- **Quantization of src1.** Upstream accepts BF16 src1 for `MUL_MAT` (#32533). The fork's q8_1 layouts (PT, SOA
  i-sum, PQ2, Q1B) and fused SwiGLU/RMS quantizers stay; the fused quantizers are F32-only (asserted in `mmq.cu`).
- **mmvq/mmq.** Upstream's Pascal DP4A table (#25479) with the fork's PTQ1_0 batch-invariant geometry and `S1_32`
  rows; upstream's multi-block CU rule with the fork's `S1_32` tiling; upstream's CDNA retune applied to the fork's
  PQ1_0/PQ2_0/IQ1_M entries. The fork's Pascal PQ2_0 ordered mat-vec stays.
- **Device type** and **graph evaluator**: upstream's cached device type (#33142); the evaluator keeps the fork's
  pre-fusion steps (gathers, FWHT, L2 hints, op timing) and then calls `ggml_cuda_try_fuse`.

### Weight scales and model loading

- Upstream attaches a weight's `<name>.scale` automatically (#32669, #28898) and dropped the per-tensor `*_s` and
  `*_in_s` fields and the scale arguments of `build_lora_mm`, `build_ffn` and `build_attn`. The fork's graphs
  (qwen35 MTP head, DFlash/DFly, DSpark-Prism) are ported to that.
- Binary-factor banks (`*_exps_v/_u`, `S1_32`): their `.scale` tensors are the bank's `s_pre`/`s_post` vectors, not
  weight scales. The bank weights are created with `TENSOR_NO_SCALE`, and the loader keeps their scales out of
  upstream's "matmul scale" buffer rule (they keep the fork's `GET_ROWS` check), so a wrongly typed scale still
  reaches the fork's type check and its message.
- `llama-quant.cpp`: upstream's `fallback_type_for` with the fork's cases (Q1_0 -> PQ1_0 with a warning, PTQ1_0/PQ2_0
  -> Q4_0) and the fork's ftypes in upstream's relocated default-type table.
- `llama-model.*`: the fork's `draft_head`, the DSpark head-source registration and the shortconv/nextn names stay.

### Graph, memory and speculative decoding

- `build_attn_mha` takes upstream's KV scales and the fork's tail: `(..., kq_scale, il, k_scale, v_scale, k_tail,
  v_tail)`; the FA node gets the bias, then the sinks, then the tail.
- `llm_graph_input_rs`: the fork's shared `set_input_rs`/`can_reuse_rs` with upstream's `set_input_rep` and
  in-place flag.
- `common/speculative.cpp` stays the fork's driver (MTP, DFlash/DSpark, EAGLE, media-aware rules). Upstream's only
  change there is the Inkling 2 DSpark Markov context in its own subclass; not adopted. The draft context keeps the
  target's `n_rs_seq`, so with a delta-net target it has `rs_replay` too (see `baffa141e`).
- DSpark/DFlash: upstream's `build_dspark_inp_block` with the fork's device-row embeddings; legacy names kept;
  the Markov `w2` bias is upstream's.
- `llama-context`, `llama-ext.h`, `llama-batch.cpp`: both sides (fork next-n generation data and device rows,
  upstream embedding spans and the decision API of #33305).

### Server, common, tools, tests

- Server: the fork's slot scheduler (upstream converged on the same better-slot split); upstream's `json_schema`
  after the fork's reasoning fields. `common.h`: the fork's KV-tail options. `json-schema.cpp`: upstream's boolean
  schemas first, then the fork's empty-union tolerance. `llama-bench`: upstream's.
- `test-backend-ops`: the fork's GDN parameters (K, rows, raw gates) with upstream's replay cases and cache-fusion
  registrations; the FA tail cases set sinks through the setter. `test-llama-archs`, `test-json-schema`,
  `test-server-component`, `test_conversion_fp8.py`: both sides.
- `test-mtmd-model.cpp` (upstream file): three `constexpr int64_t` locals become `static constexpr` because MSVC does
  not capture them in a lambda (C3493).
- **kv-tail fixtures.** With the merged generator the synthetic models of `test-llama-archs` are about ten times more
  KV-sensitive (a turbo3 cache moves the logits by 0.1-0.2 instead of about 1e-2), and the all-exact tail missed the
  absolute 1e-4 bound of check (a) on every seed. Shown on both sides: the merged `test-kv-tail` on main's fixture
  gives main's numbers, main's binary fails on the new fixture. The fixtures now use generator weights 0.03 (seed 22,
  every separation at least 20x its requirement) and 0.12 for the K-sensitive set (seed 1; at the old 0.4 four seeds
  of six failed the (c) separation).

## Fixes found by the tests

| Commit | Found by | Problem | Fix |
|---|---|---|---|
| `6d01b79c3` | Qwen 3.6 MTP regression stack, image request: HTTP 400 "number of media markers in the prompt (0) does not match number of media files (1)" | Since the merge the server takes media markers only from prompt parts the template renderer marked as media. This model's template rewrites user text with `content.replace(...)`, which returns the marker without its mark | When the marked parts do not hold one marker per file, search all parts for the marker text (a random string of the process); used only when that finds exactly one per file. Logs a warning |
| `baffa141e` | Qwen4-35B-A3B with its MTP GGUF: abort in `ggml_backend_buffer_get_type` on the first request | The draft context of a separate qwen4exp MTP head has `rs_replay` (it keeps the target's `n_rs_seq`), so its recurrent input creates `rep_n`/`rep_cols`; the MTP graph has no delta-net layer, the tensors are never allocated, and `set_input_rep` wrote into them | `set_input_rep` returns when neither tensor has a buffer |
| `660a862d5` | `test-kv-tail --gpu`: "head size 96 with the tail and -fa on was accepted" | The start-up checks in `llama-context.cpp` still looked for the tail in `src[6]` | Look in `src[8]` |

## Capabilities not preserved or changed

- Prism's ARC-LAB GDN replay is no longer used by the graphs (upstream's replay replaces it); the SYCL kernels for it
  remain but SYCL runs upstream's replay ops on the CPU.
- GDN rows mode (`src[6]` state rows) is no longer emitted by the graphs; upstream reads states in place. The op
  option stays for the CPU backend and is refused elsewhere.
- The fork's single-slot direct state gather in `build_rs` is gone (upstream's in-place reads cover the case).
- Raw (pre-activation) GDN gates are off while `rs_replay` is on (speculative decoding with a delta-net target) and on
  Metal.
- Metal's fork GDN variants are replaced by upstream's kernel.
- Upstream's Inkling 2 DSpark Markov context is not adopted (the fork's driver).
- Media markers: the server falls back to a text search when a template drops the media mark (see `6d01b79c3`).

## Validation

Builds: CPU, CUDA `sm_120a` and CUDA `sm_61`, MSVC 14.44 with CUDA 12.8, all targets, no errors. The GPU runs used a
Blackwell card with 16 GB (`sm_120a`). "main" below is `37e4b8d8e`, built from the same sources the same way.

| Check | Result |
|---|---|
| CPU CTest | 83/83 (including `test-kv-tail`, `test-kv-tail-k`, `test-factored-model`, `test-packed-experts`) |
| `test-backend-ops -b CPU` | 30,710/30,710 |
| `test-backend-ops -b CUDA0`, whole suite | 26,151/26,151 |
| CUDA `S1_32` cases (`MUL_MAT`, `MUL_MAT_ID`, `GET_ROWS`) / `MUL_GATHERED_ROWS` / `S1_32` with `GGML_CUDA_MUL_GATHERED=0` | 405/405, 49/49, 353/353 |
| CUDA `FLASH_ATTN_EXT` with the tail (`n_tail=`) / mask scan / sparse (`n_kv_max`) | 302/302, 34/34, 29/29 |
| CUDA `GATED_DELTA_NET` (fork parameters and upstream's replay cases) | 132/132 |
| `test-kv-tail --gpu`, both fixture sets, 3 runs each | 6/6 at `660a862d5` (at the merge commit the head-size-96 refusal checks failed, see the fixes) |
| `test-factored-experts` (Q8_0, F32), `test-packed-experts`, `test-factored-model` on CUDA | pass; packed experts CUDA vs CPU float NMSE 6.8e-5 at ubatch 24 |
| Gemma 4 26B-A4B + assistant (`draft-mtp`) + mmproj (AGENTS.md stack, `--n-cpu-moe 14`, Turbo KV) | pass; the same answers and draft counts as main: `42` 2/2, counting 146/146, image "MEN WALK ON MOON" 4/4, follow-up after the image 100/100; counting at 102 tokens/s (main 89) |
| Qwen 3.6 35B-A3B embedded NextN (`draft-mtp`) + mmproj (AGENTS.md stack, `--n-cpu-moe 28`, Turbo KV) | pass with `6d01b79c3`; the same answers and draft counts as main: 2/2, 138/162, 4/4, 94/110; counting at 90 tokens/s (main 89) |
| Qwen4-35B-A3B Heretic (qwen4exp, 41 GB) + its MTP GGUF as `draft-mtp` drafter + mmproj, `--n-cpu-moe 28` | pass with `baffa141e` (main cannot load it: pre-tokenizer `qwen4` unknown): `42` 2/2; counting 143/152 drafts accepted at 83 tokens/s; image "Men Walk on Moon" 1/6; follow-up after the image 96/106; 9.5 GB on the card |
| Qwen3.8-Flash-Next IQ3_XXS (qwen4exp, 76 GB), experts of layers 0-39 on the CPU (`-ot`), context 4096, Q8_0 KV | loads and generates with both builds: `42`, the same counting text; 26.3 tokens/s (main 26.2), prompt 35 tokens/s (main 27) |
| Flash-Next perplexity, 4 WikiText-2 chunks of 2048, F16 KV, same `-ot` | merged 2.0395 vs main 2.0413; KL divergence merged vs main 0.0117 (same top token 97.4 %). Controls with main's build against its own logits: a repeat 0.000000 (100 %), ubatch 256 instead of 512 0.0119 (97.4 %). The drift is the size of a change of summation order alone (MoE routing flips), not a loss |
| `windows-cuda.yml` (Windows, CUDA 12.8, `sm_61` + `sm_120`) | green at `660a862d5`, the last code commit |

Not repeated at the fix commits: the operator suites (the fixes touch only `src/` and the server). The exact-model rows
are from `baffa141e` (Gemma, Qwen 3.6, Qwen4) and the merge commit (Flash-Next); `660a862d5` changes only the tail
start-up check.

## Not verified

- Metal, SYCL, Vulkan, HIP and MUSA were not built. Their GDN changes (Metal: upstream's kernel; SYCL: refusals) and
  the FA instance filters of HIP/MUSA are untested.
- Pascal (`sm_61`): the build is complete and packaged, but the Pascal test machine was offline during this round, so
  the operator suite, the `S1_32`/tail cases and the model tests did not run there. The Pascal-specific merges (DP4A
  mmvq table, the fork's PQ2_0 ordered mat-vec, Pascal FA rules) are covered only by the `sm_120a` runs and the build.
- Speed: only the request timings above; no benchmark of the GDN replay split against upstream's single kernel, and
  no measurement of what the raw gates cost when they are off under `rs_replay`.
- Flash-Next's MTP draft head is not in the tested file; MTP was checked with Qwen 3.6 (embedded) and Qwen4 (separate
  file).
- The DFlash/DSpark/EAGLE stacks (Bonsai, Gemma EAGLE3) were not rerun; their unit tests in CTest pass.

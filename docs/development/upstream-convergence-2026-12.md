# Upstream convergence, 2026-12

Status: **merged to `main`** (`21980ba51`). Merged, built (CPU, CUDA `sm_120a` and `sm_61`), tested; the review's items
are answered in [Review round](#review-round), the second review's in [Follow-ups](#follow-ups-review-round-2) (branch
`fix/convergence-2026-12-followups`). See [Validation](#validation) and [Not verified](#not-verified).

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
| Review round | `fc338e841` and `a3b82772c` (vision context shift, both broken on `main` too), `61f4196c3` (review answers), see [Review round](#review-round) |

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
  gives main's numbers, main's binary fails on the new fixture. The fixtures now use generator weights 0.03 (seed 22;
  the separations at least 13x their 5x rule, check (a) 1.7x below its 1e-4 ceiling) and 0.12 for the K-sensitive set
  (seed 1; at the old 0.4 four seeds of six failed the (c) separation). The margins of both sets, before and after, are
  recorded in the header of `test-kv-tail.cpp`.

## Fixes found by the tests

| Commit | Found by | Problem | Fix |
|---|---|---|---|
| `6d01b79c3` | Qwen 3.6 MTP regression stack, image request: HTTP 400 "number of media markers in the prompt (0) does not match number of media files (1)" | Since the merge the server takes media markers only from prompt parts the template renderer marked as media. This model's template rewrites user text with `content.replace(...)`, which returns the marker without its mark | When the marked parts do not hold one marker per file, search all parts for the marker text (a random string of the process); used only when that finds exactly one per file. Logs a warning |
| `baffa141e` | Qwen4-35B-A3B with its MTP GGUF: abort in `ggml_backend_buffer_get_type` on the first request | The draft context of a separate qwen4exp MTP head has `rs_replay` (it keeps the target's `n_rs_seq`), so its recurrent input creates `rep_n`/`rep_cols`; the MTP graph has no delta-net layer, the tensors are never allocated, and `set_input_rep` wrote into them | `set_input_rep` returns when neither tensor has a buffer |
| `660a862d5` | `test-kv-tail --gpu`: "head size 96 with the tail and -fa on was accepted" | The start-up checks in `llama-context.cpp` still looked for the tail in `src[6]` | Look in `src[8]` |
| `fc338e841` (review round) | The vision context-shift run the review asked for: Bonsai + DSpark + mmproj at context 1024, HTTP 500 "context shift reprefill failed; the original context was restored", **on `main` too** (also on the CPU with a small Qwen2.5-VL model, both builds) | A reprefill (Turbo K, M-RoPE, hybrid memory) replays a clone of the prompt; `encode_mtmd_chunk` took the image chunk from the task's tokens, and `mtmd_batch_get_output_embd` finds a chunk by its address, so the clone's image was never found. Not a merge regression: every reprefill shift with a retained image failed on `main` | `encode_mtmd_chunk` encodes from the token list being decoded; the media batch is reset after a reprefill (it held the clone's chunks) |
| `a3b82772c` (review round) | The same run after `fc338e841`: the first reprefill succeeded, then "failed to find a memory slot for batch of size 5" and HTTP 500 "speculative batch index 2 is not inside the current sub-batch"; DSpark was disabled for the server. Latent on `main` (its first reprefill already failed) | The draft limit was `n_ctx - pos_next()`; with M-RoPE an image takes fewer positions than tokens, so near the end of the context the verify batch was larger than the free cells | The limit takes the larger of the token count and the next position: the cache holds one cell per token, and with M-RoPE an image takes fewer positions than tokens |

## Capabilities not preserved or changed

- Prism's ARC-LAB GDN replay is no longer used by the graphs (upstream's replay replaces it); the SYCL kernels for it
  remain but SYCL runs upstream's replay ops on the CPU. What SYCL users lose: with a drafter (MTP, DSpark) on a
  delta-net model, every delta-net layer's state update of the speculative context runs on the CPU (the SYCL backend
  logs it once); plain decoding keeps the SYCL kernels. Not measured (no SYCL device); `docs/backend/SYCL-bonsai.md`
  says so and no longer documents the removed `LLAMA_GDN_REPLAY` switch.
- The L8V GDN verify kernel (`cuda-gdn-verify.md`, opt-in `GGML_CUDA_GDN_L8=1`, off by default) needs more than one
  snapshot slot, and no graph builds a GDN op with snapshot slots any more (the replay keeps one state, `K = 1`), so it
  and the other `K > 1` CUDA variants are reached only by `test-backend-ops`. Marked unreachable in the code, in
  `ggml.h` and in `cuda-gdn-verify.md` rather than ported to the replay: it was off by default, its measured
  model-level effect was 0.99-1.02x, and the replay path runs verify batches of up to 13 tokens as fast as `main`'s
  snapshot path (see [Review round](#review-round)).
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
| `windows-cuda.yml` (Windows, CUDA 12.8, `sm_61` + `sm_120`) | green at `660a862d5`, the last code commit of the first round; the review round's run is in [Review round](#review-round) |

The rows above are from the first round: the exact-model rows from `baffa141e` (Gemma, Qwen 3.6, Qwen4) and the merge
commit (Flash-Next). The operator suites, the Pascal card, the Bonsai stack and the speed measurements of the review
round follow below.

## Review round

Review: [`reviews/2026-12-upstream-convergence--claude-sonnet-5.5.md`](reviews/2026-12-upstream-convergence--claude-sonnet-5.5.md)
(no Critical finding). Answered by an AI agent (Claude Opus 5.5). "main" is `37e4b8d8e` built the same way; the GPU
runs are on the RTX 5080 class card. The Bonsai stack is the "Recommended launch" of
[`bonsai-dspark-turboquant.md`](bonsai-dspark-turboquant.md) with the owner target (LowDeg Q2_0), the Q4_1 DSpark
sidecar at depth 4, the Q8_0 mmproj, Turbo3/Turbo3 target KV, Q8_0 draft KV, context 32768. Requests at temperature 0;
speeds are decode tokens/s, the median of three 400-token answers in one server.

| Item | Outcome |
|---|---|
| Important 1: Bonsai + DSpark + mmproj vs `main` | Same answers and draft counts: `42` (0/8 drafts accepted both), counting to 60 (134/144 both), the image headline "MEN WALK ON MOON / ASTRONAUTS LAND ON PLAIN; ..." (9/64 both), the follow-up after the image (87/92 both). A 400-token explanation diverges at character 479 of about 1,700 (drafts 248/601 vs 244/614): a near tie, the same place where `main`'s own text with and without the drafter diverges (485) and the branch's with raw gates on and off (485). Speed with DSpark 139.2 / 137.8 / 139.5 tokens/s at `660a862d5` / `61f4196c3` / `a3b82772c` against `main`'s 136.1 (+1 to +2.5 %). Without a drafter 89.8 / 89.7 / 89.6 against 91.1 / 90.9 / 90.8 in three interleaved server pairs: **1.3 % slower**, cause not isolated (raw gates are on in both); found and fixed in the [follow-ups](#follow-ups-review-round-2) |
| Important 2: Pascal (`sm_61`) | Run on the GTX 1080 (package built at `660a862d5`; later commits change CUDA sources only in comments): `S1_32` 405/405, `MUL_GATHERED_ROWS` 49/49, FA tail 302/302, `GATED_DELTA_NET` 132/132, `test-kv-tail --gpu` OK on both fixture sets, factored/packed/model tests pass, whole `test-backend-ops` suite 25,983/25,983 |
| Important 3: L8V verify kernel | Marked unreachable, not ported (see [Capabilities not preserved](#capabilities-not-preserved-or-changed)). Verify batches of 8-16 tokens: DSpark clamps to its trained block of 4, so n-gram drafting (`ngram-simple`, up to 12 drafts, verify batches up to 13 tokens) on the Bonsai target: the same output and drafts (797/989) on both builds, 278.8 tokens/s against `main`'s 279.3 (`main` writes 13 snapshot slots, the branch replays) |
| Important 4: raw gates off under `rs_replay` | Accepted knowingly. Bonsai without a drafter: raw gates on 89.8, off 89.2 tokens/s (0.7 %, an upper bound for what speculative decoding loses); with DSpark the branch is faster than `main` anyway. Qwen 3.6 NextN: spec 78.0 vs `main` 78.2, no drafter 65.3 vs 66.6, raw off 66.0 (CPU-bound MoE, run-to-run spread about 3 tokens/s). Qwen4-35B-A3B Heretic: its merged `ssm_beta_alpha` tensor never takes raw gates; MTP 79.1 vs no drafter 56.2 tokens/s; `main` cannot load it |
| Important 5: SYCL | Doc fixed (no `LLAMA_GDN_REPLAY`; with a drafter the delta-net updates run on the CPU; not measured); the SYCL backend logs once when it refuses a replay op. SYCL not built here |
| Important 6: vision context shift, DSpark past 4096 | Context 1024 with the image in the prompt, counting to 400. **Failed on `main` and on the merge** (HTTP 500 at the first reprefill); fixed by `fc338e841` and `a3b82772c`. At `a3b82772c`: Bonsai + DSpark three reprefill shifts with the image kept, counting to 377 without a gap, 1,118/1,121 drafts accepted; a kept prefix ending inside the image snapped past it (`n_keep` 8 -> 304); then `42` and the headline in the same server. Gemma 4 Turbo + assistant: two reprefill shifts, counting to 302, 932/932 drafts. Qwen 3.6 Turbo + NextN: three shifts, counting to 302, 850/1,093 drafts. Gemma 4 with a q8_0 cache (in-place shift, no drafter): as `main` (the same counting to 302 across two shifts, `n_keep` snapped 9 -> 135; after the snapped shift has evicted the instruction both builds slip once, at different numbers). DSpark past 4096: a 6,006-token prompt, 30/30 records repeated exactly, 321/340 drafts accepted at positions 6,006-6,413, identical to `main`; a 3,848-token prompt crossing 4096 while drafting, identical output (712/744 vs 710/752 drafts) |
| Minor 1, 3, 4, 7 | Comments at the MMA `type_K == type_V` assert and the replay-input guard; `segs` restored before the throw; ARC-LAB replay and rows mode marked unreachable in `ggml.h` (`61f4196c3`) |
| Minor 2 | A tail on an attention with a bias is refused at context creation (exception in the graph build at reserve) instead of aborting |
| Minor 5 | Old and new margins of both `test-kv-tail` fixture sets recorded in its header; the tightest is check (a) on the base set, 1.7x below its ceiling (was 5.1x) |
| Minor 6 | At `61f4196c3` on the RTX 5080: `S1_32` 405/405, gathered 49/49, no-fuse 353/353, FA tail 302/302, mask scan 34/34, sparse 29/29, GDN 132/132, `test-kv-tail --gpu` 6/6, factored/packed/model tests pass, whole suite 26,151/26,151. CPU: CTest 83/83 at `a3b82772c`, `test-backend-ops -b CPU` 30,710/30,710 (`a3b82772c` changes only the server) |
| Required regressions at `a3b82772c` | Gemma 4 + assistant + mmproj: 2/2, 146/146, 4/4, 100/100; Qwen 3.6 NextN + mmproj: 2/2, 138/162, 4/4, 94/110 (the same as at `baffa141e` and on `main`) |
| `windows-cuda.yml` | green at `a3c103a23` (dispatched run, the code of `a3b82772c` plus the docs); this line is a docs-only commit after it |

## Follow-ups (review round 2)

Review: [`reviews/2026-12-upstream-convergence-round2--claude-sonnet-5.5.md`](reviews/2026-12-upstream-convergence-round2--claude-sonnet-5.5.md)
(no Critical finding). Answered by an AI agent (Claude Opus 5.5) on `fix/convergence-2026-12-followups` from `main`
`21980ba51`: `4d5a18341` (the slowdown), `faca60eb4` (server tests), `81e128166` (minor items). "main" below is
`37e4b8d8e`, the commit before the convergence; GPU runs on the RTX 5080 class card, requests at temperature 0, speeds
are decode tokens/s (median of three 400-token answers in one server).

| Item | Outcome |
|---|---|
| I1: Bonsai without a drafter 1.3 % slower | **Cause confirmed as the review guessed.** `GGML_CUDA_OP_TIMING` (CUDA graphs off) on Ternary Bonsai 27B without a drafter: on `main` the conv `CONCAT` of each of the 48 delta-net layers carries the fused conv chain and its `CPY`, `SSM_CONV`, `SILU` and `L2_NORM` launch nothing; on `21980ba51` the conv state reaches the `CONCAT` as a view of its cache row (upstream's `build_rs` reads in place when there are no rollback snapshots), the matcher wanted a `GET_ROWS`, and `CONCAT`, `CPY`, `SSM_CONV` (+`SILU`) and `L2_NORM` launch separately (four kernels instead of one per layer). Fixed in `4d5a18341`: the matcher also takes `RESHAPE(VIEW(cache row))`; the row is read at the `CONCAT` in both forms, so nothing is skipped earlier, and the fused kernel reads the row without ids (same arithmetic per element; bit-identical outputs measured in review round 3, `test-gdn-conv-fusion`). With the fix the `CONCAT` carries the chain again. **The evidence is the op timing**: on the fix the conv chain's `CPY`, `SSM_CONV`, `SILU` and `L2_NORM` launch nothing again (`CONCAT` 0.264 ms per graph carries the chain, the others 0.026-0.048 ms, `main`'s pattern; on `21980ba51` `SSM_CONV`(+`SILU`) 0.247, `L2_NORM` 0.222, `CPY` 0.218). The decode speeds of three interleaved rounds `main` / `21980ba51` / fix, 91.5 / 90.2 / 91.9, 91.7 / 92.2 / 93.2, 91.3 / 90.8 / 92.1 tokens/s, are within their own spread (0.4 % on `main`): the fix is no longer below `main`, no gain is claimed; the nine 400-token answers, `42` and the counting are identical. The review's second candidate (the zero-row `GET_ROWS`, `CPY` and fill nodes) launches nothing: the CUDA backend skips empty nodes |
| I1, no change elsewhere | Bonsai + DSpark (replay graphs): identical answers and drafts (`42` 0/8, counting 134/144, explanation 248/601, image 9/64, after the image 87/92, long records 712/744 and 321/340), 140.1 vs 141.2 with the fix. Qwen 3.6 NextN: identical texts and drafts (2/2, 138/162, 214/368), 75.7 vs 75.1; no drafter 64.9 vs 64.8 (the fusion does not apply to `qwen35moe`, which normalizes q and k separately). Qwen4-35B-A3B + MTP GGUF: identical texts and drafts (2/2, 143/152, 230/337); MTP 74.9 / 76.2 vs 74.8 / 77.5 in two interleaved pairs, no drafter 43.6 vs 43.6 (a first pair at 76.2 vs 58.6 did not repeat). Flash-Next IQ3_XXS: `42` and the counting identical to `21980ba51`, the first convergence round and `main`. AGENTS.md regressions with the fix: Gemma 4 + assistant + mmproj 2/2, 146/146, 4/4, 100/100; Qwen 3.6 NextN + mmproj 2/2, 138/162, 4/4, 94/110, identical texts |
| I2: no regression test for the server fixes | `tools/server/tests/unit/test_ctx_shift_vision.py` on the small-test fixture (Qwen3.5 based VLM with an MTP head: hybrid memory, so every shift is a reprefill, and M-RoPE): an image in a 512-token context with the whole prompt kept and twice the context generated, without a drafter, with `draft-mtp` and with `draft-simple` (the model as its own draft); and `draft-mtp` with an image generated to the end of the context without a shift, then a text request that must still draft. All four fail with a server built at `37e4b8d8e` ("context shift reprefill failed", "speculative batch index 2 is not inside the current sub-batch") and pass at `faca60eb4` (CPU builds) |
| I3: vision shift with other drafters | Context 1024, the image kept through reprefill shifts, as for DSpark in the review round. `draft-simple` (Qwen2.5-VL 3B as its own draft, M-RoPE): three shifts with the image, counting to 302 without a gap, 474/474 drafts; the snapped shift, `42` and the headline after it. EAGLE3 (Gemma 4 26B-A4B with its EAGLE3 speculator, Turbo KV): three shifts with the image, no error, the headline after them; **but the text differs from the target's own greedy text before any shift** ("29, 30, 3, 32" where the target alone writes "29, 30, 31, 32"), also at context 4096 without a shift, and identically on `main` and `21980ba51`; text-only counting matches the target. A pre-existing EAGLE3 defect with media in the context, not fixed here. DFlash: the DSpark sidecar under `--spec-type draft-dflash` is promoted to DSpark by its metadata, and the DFlash2 draft for Qwen3.8-27B is refused at load (M-RoPE draft cache cannot shift; see [Not verified](#not-verified)); the Qwen3.8 target ran the shift set without the drafter (counting to 302, four reprefills). The server tests above cover `draft-mtp` and `draft-simple` on the CPU |
| M1: SYCL log | `std::once_flag` instead of an unsynchronized `static bool`; a fixed `ggml_sycl:` prefix instead of `__func__`; the SYCL doc quotes the new text. The snippet compiles on its own against the tree's `ggml-impl.h`; the SYCL file is still uncompiled here |
| M2: `kq_b` comment | The comment at the tail-with-bias refusal now says that the plain KV path passes `kq_b` (T5's decoder self-attention) |
| M3: `test-kv-tail` | Check (a)'s absolute ceiling 1e-4 -> 2e-4 (3.4x / 3.6x / 23x above the measured 5.8e-5 / 5.6e-5 / 8.7e-6; still at least 12x below what a plain turbo cache moves these logits; the relative 100x rule unchanged); "at least 65x (13x the 5x rule)" in `tests/CMakeLists.txt` |
| M5 | The `a3b82772c` row above gives the reason (cells, not positions) |
| Tests | CPU: CTest 83/83, `test-backend-ops -b CPU` 30,718/30,718 (the 8 new in-place `GDN_CONV_CHAIN` cases). RTX 5080 at `81e128166`: `GDN_CONV_CHAIN` 42/42 fused and 42/42 with `GGML_CUDA_GDN_FUSION=0`, `SSM_CONV`/`L2_NORM`/`CONCAT` 570/570, `S1_32` 405/405, gathered 49/49, no-fuse 353/353, FA tail 302/302, mask scan 34/34, sparse 29/29, `GATED_DELTA_NET` 132/132, `test-kv-tail --gpu` 6/6, factored/packed/model tests pass, whole suite 26,159/26,159. GTX 1080 (`sm_61`, built at `81e128166`): `GDN_CONV_CHAIN` 42/42 fused and 42/42 with `GGML_CUDA_GDN_FUSION=0`, `SSM_CONV`/`L2_NORM`/`CONCAT` 570/570, `S1_32` 405/405, gathered 49/49, FA tail 302/302, `GATED_DELTA_NET` 132/132, `test-kv-tail --gpu` both sets, factored/packed/model tests pass, whole suite 25,991/25,991. `windows-cuda.yml`: green at `81e128166` (dispatched run; the docs commit after it changes no code) |

Also seen: Qwen 3.6 without a drafter has written a different explanation on the branch than on `main` since the
convergence (already in the review round's runs; unchanged by these follow-ups): the fourth token is " operates" on `main`
(log-probability -0.61 against -0.83 for " works") and " works" on the branch (-0.56 against -0.90), a near tie that
the merged numerics decide the other way; `42`, the counting and all draft counts are identical.

## Follow-ups (review round 3)

Review of the follow-ups: [`reviews/2026-12-convergence-followups--claude-sonnet-5.5.md`](reviews/2026-12-convergence-followups--claude-sonnet-5.5.md)
(approve for main; one Important and six Minor findings, all answered here). By an AI agent (Claude Opus 5.5) on
`fix/flash-next-runtime-2612` from `main` `aa93be10b`; the branch's other work is in
[`flash-next-runtime-2612.md`](flash-next-runtime-2612.md).

| Item | Outcome |
|---|---|
| Important 1: no test can tell whether the fusion fired | The CUDA backend counts what the GDN conv chain fusion did at each `CONCAT` with the chain's state form: fused from a skipped gather, fused in place, or unfused (`ggml_backend_cuda_gdn_conv_stats` / `_reset` / `_fusion_override`, proc addresses of the CUDA registry, like the S1_32 gather counters). Every `GDN_CONV_CHAIN` case of `test-backend-ops` checks them on CUDA after its run: the forms the matcher covers must have fused, of their kind (none unfused), unless `GGML_CUDA_GDN_FUSION=0`, and then none fused. A matcher that stops matching now fails the suite instead of only slowing the decode. With CUDA graphs the counters count captures, not replays (stated at the counters) |
| Minor 1: only positive cases | Negative cases that must run unfused and give the CPU's values, counters checked: two sequences in one ubatch (3D state; 1 and 4 tokens), an in-place view 16 floats past a row start (2 cases), and the rollback-snapshot state as `build_rs` builds it (a view of the gathered states, not of the cache the `CPY`s write; 2 cases). The last replaces the in-place-with-snapshots case of the first version, a graph the model never builds |
| Minor 2: `gr->view_src != s0->view_src` cannot fail | Removed; the comment there says why (a `RESHAPE` of a `VIEW` shares the `VIEW`'s base) and what keeps the in-place form safe: the base has the cache's shape and type, the state starts at a whole row inside it, and every conv-state `CPY` writes whole rows of that base, so a view of any other tensor (the snapshot form above) runs unfused |
| Minor 3: the server tests are weaker than their comments | `test_ctx_shift_reprefill_keeps_image` reads the server's own log (info level): at least one `slot context shift` line, each a reprefill keeping the whole prompt (`n_keep` equals the prompt's tokens, the image's included), and one re-encoded media chunk inside the kept prompt per shift; the reprefill now logs each media chunk it re-encodes. Measured on the CPU: 3 shifts and 3 re-encoded image chunks in each of the three runs (no drafter, `draft-mtp`, `draft-simple`); 4/4 pass |
| Minor 4: "bit-identical" was read from the code | Measured: `test-gdn-conv-fusion` runs each chain on CUDA with the fusion forced on and then off from the same inputs and compares the L2-norm and SILU outputs and the whole conv-state cache byte for byte, the counters checked for both runs (gathered state with 1-16 tokens and 0-7 snapshot rows, in-place state; 19 cases): every case fused of its kind in the forced-on run, unfused in the forced-off run, and the
outputs are byte for byte the same, on the GTX 1080 and the RTX 5080 class card 19/19 on both. A first version of the
test marked the SILU and L2_NORM outputs as graph outputs, which the matcher (rightly) leaves unfused; the counter
check caught it on the first GPU run |
| Minor 5: speed within noise | The I1 row now states the op timing as the evidence and the tokens/s only as "no longer below `main`" |
| Minor 6: `a.cache` means two things | The fused kernel takes `state_src` (in place: the state row itself) separately from `cache` and `ids` (gathered: the row `ids[0]` of the cache); exactly one is used (asserted at the launch), and `cache_dst` is the base of the rows written back in both forms |
| Tests | CPU: CTest 85/85 (with `test-mtp-nextn-rows` and `test-gdn-conv-fusion`, which reports a skip without a CUDA device), `test-backend-ops -b CPU` 30,723/30,723 (the 5 new negative `GDN_CONV_CHAIN` cases), server pytest `test_ctx_shift_vision.py` 4/4. RTX 5080 class card: `GDN_CONV_CHAIN` 47/47 fused and 47/47 with `GGML_CUDA_GDN_FUSION=0` (counters checked), `test-gdn-conv-fusion` 19/19, `SSM_CONV`/`L2_NORM`/`CONCAT` 570/570, `S1_32` 405/405, gathered 49/49, no-fuse 353/353, FA tail 302/302, mask scan 34/34, sparse 29/29, `GATED_DELTA_NET` 132/132, `test-kv-tail --gpu` 6/6, factored/packed/model tests pass, whole suite 26,164/26,164. GTX 1080 (`sm_61`): `GDN_CONV_CHAIN` 47/47 fused and 47/47 with `GGML_CUDA_GDN_FUSION=0` (counters checked), `test-gdn-conv-fusion` 19/19, `SSM_CONV`/`L2_NORM`/`CONCAT` 570/570, `S1_32` 405/405, gathered 49/49, FA tail 302/302, `GATED_DELTA_NET` 132/132, `test-kv-tail --gpu` both sets, factored/packed/model tests pass, whole suite 25,996/25,996. `windows-cuda.yml`: green (dispatched runs at `b43ea1ad1` and `23a42a74a`; the docs commits after them change no code) |

## Not verified

- Metal, SYCL, Vulkan, HIP and MUSA were not built. Their GDN changes (Metal: upstream's kernel; SYCL: refusals) and
  the FA instance filters of HIP/MUSA are untested.
- Pascal (`sm_61`): run in the review round (see there) with the package built at `660a862d5`; the later commits change
  CUDA sources only in comments. No exact model was run on the Pascal card.
- Speed: no isolated benchmark of the GDN replay split against upstream's single kernel. The Bonsai no-drafter loss
  of the review round is found and fixed (see [Follow-ups](#follow-ups-review-round-2)). Qwen 3.6 without a drafter
  is 1 % below `main` in two interleaved pairs (65.1 / 65.0 against 64.7 / 63.6 tokens/s; 2 % in the review round);
  the conv chain fusion does not apply to it on either build (`qwen35moe` normalizes q and k separately), so its cause
  is elsewhere and not isolated (CPU-bound MoE, run-to-run spread up to 3 tokens/s).
- Flash-Next's MTP draft head is not in the tested file; MTP was checked with Qwen 3.6 (embedded) and Qwen4 (separate
  file). (Since run: Flash-Next with its compressed head inside the model's GGUF at 128k, see
  [`flash-next-runtime-2612.md`](flash-next-runtime-2612.md).)
- EAGLE3 with an image in the prompt does not reproduce the target's greedy text (see
  [Follow-ups](#follow-ups-review-round-2), I3); the same on `main`. Not fixed. (Later: on the CPU not an EAGLE3
  defect: with turbo4/turbo2 the target itself miscounts after an image and EAGLE3 differs from it only at a 0.09-nat
  tie; with F16 KV the two are token-identical. See [`defect-sweep-2026-12.md`](defect-sweep-2026-12.md).)
- DFlash proper with an image: the only DFlash draft at hand (DFlash2 for Qwen3.8-27B) belongs to an M-RoPE target,
  and the fork refuses DFlash drafts for M-RoPE targets at load ("requires a shift-capable draft KV cache for
  long-context rollover"; the same on `main`). DSpark, which shares the image-feature path, was run.

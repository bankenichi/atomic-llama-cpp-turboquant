# Review of the 2026-12 upstream convergence, review round (`6e707b66f..c0d2334c7`)

**Disclosure: this review was written by Claude Sonnet 5.5 (an AI model made by Anthropic). The code it reviews was
written by an AI agent as well (Claude Opus 5.5). It is committed unedited.** The reviewer had read-only access
(git and file reading); nothing was built or run, so every statement below comes from reading the diff and the code
around it, and is marked where it is an inference.

Branch `integration/upstream-2026-12`, commits `fc338e841`, `61f4196c3`, `a3b82772c`, `a3c103a23`, `c0d2334c7`. They
answer `docs/development/reviews/2026-12-upstream-convergence--claude-sonnet-5.5.md`.

## Verdict

**Approve for `main`. No Critical finding.** Both server fixes are correct as far as the code shows, they change
nothing for text-only requests, and they fix defects that already exist on `main`. Two Important items are about
what the branch does not prove or does not explain: the open 1.3 % no-drafter slowdown has a probable, checkable
cause (below), and the fixes have no regression test in the tree.

## Critical

None.

## Important

### I1. The 1.3 % no-drafter slowdown: the CUDA GDN decode fusions can no longer match the branch's graph (probable cause)

Where: `ggml/src/ggml-cuda/fusion.cu` (`ggml_cuda_try_gdn_conv_gather_skip` ~l.1117, `ggml_cuda_gdn_conv_match`,
`ggml_cuda_try_gdn_gather_skip` ~l.1165) against `src/llama-graph.cpp` `build_rs` (~l.4481-4537) and
`src/models/delta-net-base.cpp` `build_conv_state` (~l.61-89).

Scenario (reading, not measured): the fork's decode fusions are pattern matches on `GET_ROWS` nodes.
- The conv chain fusion starts at a conv-state `GET_ROWS` whose output goes through `RESHAPE` into the `CONCAT`
  (`t->src[0]->src[0] != gr` is the test), then folds the `CPY`s, `SSM_CONV`, `SILU` and the q/k `L2_NORM` into one
  launch.
- The state gather fusion starts at a `GET_ROWS` that feeds `RESHAPE` and then `GATED_DELTA_NET` `src[5]`.

With upstream's `build_rs`, a context without rollback (no drafter: `n_rs_seq == 0`, so `from_cache` and `in_place`)
does not hand the readers a `GET_ROWS` result. It gathers `n_move = 0` rows and returns
`ggml_view_2d(states, ..., rs_head*nb[1])`, a view of the cache. The conv state and the GDN state are therefore views,
not `GET_ROWS` nodes, and neither matcher can fire. A drafter context uses `rs_replay`, which has its own graph and
kernel, so those fusions do not apply there either. On `main`, the gathered path fed both matchers for the same
single-token decode (the fork's own `build_rs` with `gdn_state_rows` off on CUDA). The branch therefore likely
launches, per delta-net layer, a few more kernels (state copy, conv `CONCAT`, `SSM_CONV`, `SILU`, `L2_NORM`, the conv
`CPY`) than `main`, which fits a small constant loss that does not depend on the drafter and that the DSpark speedup
hides. Qwen 3.6 without a drafter shows the same sign (66.6 vs 65.3).

A second, smaller candidate in the same function: `build_rs` still emits the zero-row `GET_ROWS`, the zero-row `CPY`
and the zero-size `fill_inplace` view for every layer at every step, so the graph carries empty nodes.

Fix / check: (1) dump the node list of one Bonsai decode graph on `main` and on the branch (or count launches per
token in a profiler) and see whether the fused conv launch is still there; (2) if it is gone, teach
`ggml_cuda_gdn_conv_match` and the gather skip to accept a cache view (`VIEW` of the cache at `rs_head`, ids unnecessary
because the row is contiguous at a known offset) as the source instead of a `GET_ROWS`, which is also simpler than the
gathered form; (3) skip the zero-row nodes when `in_place` and `n_move == 0`. Until measured, the document should say
"probable cause: fusion matchers no longer match", not "not isolated".

### I2. No regression test for either server fix

Where: `tools/server/server-context.cpp` (the reprefill block ~l.4000-4070 and `get_n_draft_max` ~l.653-680); no file
under `tools/server/tests` or `tests` changed.

Scenario: both bugs sat unseen on `main` because nothing exercises a context shift with a retained image, or a nearly
full context with an image and speculation. The only evidence is out-of-tree scripts and a smoke run. A later merge of
`server_tokens` or `mtmd_batch` can bring either back silently.

Fix: add a server test with the small test vision model that the server test suite already downloads: a context of
about 1 KiB, one image in the first message, generation past the shift, expecting HTTP 200 and `truncated`; and a case
at `n_ctx - n_tokens` < draft size with an n-gram drafter, expecting no error.

### I3. Vision shift coverage by speculation type is incomplete

Where: `docs/development/upstream-convergence-2026-12.md`, "Not verified".

What was run with an image through a reprefill shift: DSpark (Bonsai), MTP (Qwen NextN, Gemma assistant). Not run
with a shift: DFlash, EAGLE3, draft-simple, n-gram (the n-gram run had no shift). The code path is shared
(`process_mtmd_chunk` -> `common_speculative_begin_media` -> `common_speculative_process` -> a final
`common_speculative_begin`), so no failure is expected, and n-gram is stateless; but AGENTS.md item 2 makes EAGLE and
draft-simple "explicit private position domains", exactly the kind of state a reprefill must rebuild. The document does
list this honestly; it is still the largest untested corner of the fix.

Fix: one shift run each for EAGLE3 and draft-simple with an image (CPU with the small model is enough), or state in
AGENTS.md that they are untested after a shift.

## Review of the two server fixes

### `fc338e841` (encode the media of a reprefill from the replayed tokens): correct

- Root cause is as stated: `mtmd_batch_get_output_embd(batch, chunk)` finds the embeddings by chunk address, and the
  old `encode_mtmd_chunk` always looked the chunk up in `slot.task->tokens`, while the reprefill decodes a clone
  (`retained`). Taking `input_tokens` as a parameter fixes both call sites (reprefill and `add_prompt_mixed`, which
  passes the same list it decodes). The batching loop (`find_next_media_chunk`) now walks the list being decoded, so a
  second retained image is batched by its index in `retained`, not by an index of the pre-shift task.
- Positions and spans: unchanged and right. `process_mtmd_chunk` takes `slot.prompt.tokens.pos_next()` after
  `prompt.clear()`, M-RoPE positions come from `mtmd_helper_decode_image_chunk`, and the slot's own tokens get
  `push_back(chunk.get())` (a copy, not the clone's object), advancing by `n_tokens_out` (the token count, not the
  position count). Token span and position span stay separate, which is what AGENTS.md item 5 needs.
- `slot.mbatch.reset()` after the loop is needed and sufficient: the batch holds addresses of chunks inside
  `retained`, which dies at the end of the block. It is reset on the failure path too (the rollback only reloads
  states). Nothing keeps a pointer into `retained` afterwards (`common_speculative_begin_media` takes integers; the
  post-decode callback copies embeddings).
- Speculation: DSpark/DFlash get their pooled features through the same `post_decode_cb`; MTP/EAGLE/draft-simple use the
  final `common_speculative_begin(spec, slot, text tokens)`; n-gram has no state. `can_speculate()` gates the callback
  so a loaded mmproj alone feeds no drafter (AGENTS.md item 1 holds). Text-only reprefill: `retained` has no
  `NULL` tokens, `process_mtmd_chunk` is not entered, the extra `mbatch.reset()` is a no-op. No regression.
- Cost, not a defect: every reprefill re-encodes each retained image (no embedding cache) on the server thread. Fine for
  now; note it next to the shift documentation.

### `a3b82772c` (size the draft by the cache cells): correct

- The shift trigger (`n_tokens() + 1 >= n_ctx`) and the cache occupancy count one cell per token; `pos_next()` counts
  positions, which are fewer than tokens after an M-RoPE image. The old limit `n_ctx - pos_next() - 2` therefore
  overestimated free space by the image's token-minus-position gap. `n_ctx - max(n_tokens, pos_next) - 2` is the
  right bound: one cell for the sampled token, up to `n_draft` for the draft, one left for the shift check.
- `max` is the safe choice for models where positions can exceed tokens (a model with a larger position stride); it can
  only shorten a draft.
- Text-only: `pos_next() == n_tokens()` (also after an in-place shift, which lowers both by `n_discard`), so the value
  is identical. No regression. `spec_depth_max` already used `n_tokens()`, so the two limits now agree.
- Other `pos_next()` uses (the positions of the verify batch) are positions and stay correct; none of them is a
  capacity check.
- Residual: nothing guards `ctx_dft` capacity here, but DSpark/DFlash use a private window (cap 4096) and the
  MTP/EAGLE contexts follow the target's cell count, so the same bound covers them.

## L8V and the other `K > 1` paths

Marked unreachable consistently (`ggml.h`, `gated_delta_net.cu`, `cuda-gdn-verify.md`). I checked the claim in the
code: the only graph builders in `src/models` call `ggml_gated_delta_net_ext` (`K = 1`); the deprecated
`ggml_gated_delta_net(..., K)`, `_rows` and `_replay` have no caller under `src`. `GGML_CUDA_GDN_L8=1` therefore changes
nothing in a model run, and the doc says so at the top. Nothing reachable is left broken. Documentation gap only: the
`ggml.h` note says CUDA, Metal, SYCL and Vulkan "refuse" the rows op while the SYCL branch of `supports_op` still
accepts the replay op for the scalar-gate head-128 case; harmless, since no graph builds it.

## Minor

- M1. `ggml/src/ggml-sycl/ggml-sycl.cpp` ~l.9927-9940: the one-time log uses a plain `static bool` set from
  `supports_op`, which can be called from more than one thread; the race is benign (at worst two lines). The line
  prints `__func__`, which is `do_ggml_backend_sycl_device_supports_op`; a fixed prefix reads better. The code is
  uncompiled (SYCL is not built here), so a compile check by someone with the toolchain should come before relying on
  it. The doc text and the log message agree.
- M2. `src/llama-graph.cpp` ~l.3452-3457: the new refusal is right (without it `ggml_flash_attn_ext_add_tail` asserts),
  but the comment is wrong that "only the iswa path has a bias": the plain KV `build_attn` passes `kq_b` to
  `build_attn_mha` too (T5's decoder self-attention uses it). Such a model would already have failed later at "the
  exact KV tail needs flash attention", so the refusal is still an improvement; correct the comment. The throw also
  leaves `cparams.mtp_chain_n` and `n_outputs` modified inside `graph_reserve`, harmless because the half-built context
  is destroyed. The refusal has no test.
- M3. `tests/CMakeLists.txt` ~l.305 and the `test-kv-tail.cpp` header: the CMake line says the separations are "at least
  13x their 5x rule" while the header lists them as "78x / 68x / 65x (rule 5x)". Both are right (65 / 5 = 13) but one
  reader will think 13x is a separation. Say "at least 65x, 13x the rule". More important: check (a) of the base set is
  now 1.7x below its absolute 1e-4 ceiling (5.8e-5 and 5.6e-5; it was 5.1x). That is a thin margin for a test run on
  other CPUs (AVX-512, NEON, different `q8_0` dot product order). Consider a ceiling set from the measured value (for
  example 2e-4) or a relative check, rather than lowering the stdev again.
- M4. `tools/server/server-common.cpp` ~l.1291-1294: the `segs` restore is correct (`split_parts(false)` recomputes the
  marked count that the following check compares). The fallback that found the wrong count leaves `n_media` unchanged,
  as intended. No issue.
- M5. `docs/development/upstream-convergence-2026-12.md`: the new row for `a3b82772c` says "the larger of the token
  count and the next position". Add the one-line reason (cells, not positions) the code comment already has.
- M6. `docs/development/upstream-convergence-2026-12.md` "Review round": says the Pascal package was built at
  `660a862d5` and "later commits change CUDA sources only in comments". I confirmed it for the two CUDA files in this
  diff (`fattn-mma-f16.cuh`, `gated_delta_net.cu`: comments and one assert comment only). Correct.

## Public-repo rule

Checked every added line of the diff and the five commit messages for drive letters, local paths, user or machine
names, driver versions and private project names. Found none. What remains is generic: "owner" as a role in the status
line and the target-model line ("owner target (LowDeg Q2_0)", which names a published model file already present in
`bonsai-dspark-turboquant.md` on `main`), GPU model names (a card name, not a machine or driver), "Flash-Next" (already
used in the earlier documents of this branch). Commit identity is the repository's noreply address. If the repository
wants no hardware identification at all, "the CUDA card" would do, but it is not a violation of the stated rule.
This review itself contains none of those items.

## Summary table

| ID | Severity | Where | One line |
|---|---|---|---|
| I1 | Important | `fusion.cu` GDN matchers vs `build_rs` in-place views | Probable cause of the 1.3 % no-drafter loss: conv and state-gather fusions no longer match |
| I2 | Important | `server-context.cpp` | No regression test for the reprefill image fix or the draft limit |
| I3 | Important | Not-verified list | DFlash, EAGLE3, draft-simple not run through a vision shift |
| M1 | Minor | `ggml-sycl.cpp` | Unsynchronized static, `__func__` in the log text, uncompiled |
| M2 | Minor | `llama-graph.cpp` | Comment says only iswa has a bias; T5 passes `kq_b` on the plain KV path |
| M3 | Minor | `CMakeLists.txt`, `test-kv-tail.cpp` | "13x" wording; (a) margin 1.7x on an absolute ceiling |
| M5 | Minor | convergence doc | State the cells-vs-positions reason in the table |

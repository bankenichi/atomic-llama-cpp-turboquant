# Review: 2026-12 convergence follow-ups (branch `fix/convergence-2026-12-followups`)

This review was written by Claude Sonnet 5.5 (an AI model made by Anthropic). The code it reviews was written by an AI agent as well (Claude Opus 5.5). It is committed unedited. The review was read-only: git and file reading only, nothing was built or run. Statements about runtime behaviour are therefore read from the code and from the implementer's report, and inferences are marked as such.

Reviewed: `git diff 21980ba51..aa93be10b` (4 commits, 12 files) in the worktree `fu-2612`, against the implementer's report and the round 2 review (I1-I3, M1-M3).

## Verdict

**Approve for main.** No Critical and no Important finding that blocks the merge. The conv chain fusion matches exactly the cases it can handle, falls back cleanly otherwise, and reads and writes the same memory at the same graph position as the unfused graph. I1, I2 and M1-M3 are answered. One non-blocking test gap is listed under Important (nothing in the suite can detect the matcher silently not firing, which is exactly how I1 got through the merge). The public diff has no local or personal data.

## Critical

None.

## Important

### 1. No test can tell whether the fusion fired (non-blocking)

- Where: `tests/test-backend-ops.cpp:5685` (`test_gdn_conv_chain`, in-place cases added near the existing `GDN_CONV_CHAIN` list); `ggml/src/ggml-cuda/fusion.cu:1159`.
- Scenario: `test-backend-ops` compares the CUDA result with the CPU result. A fused and an unfused run give the same numbers, so if a later change to `build_rs`, the CPY layout or the matcher makes `ggml_cuda_gdn_conv_match` return false for the view form, all 42 cases still pass and the decode slows by 1.3 % again, unnoticed. That is the I1 failure mode. The "fused 42/42 and unfused 42/42" runs in the report prove the numbers agree, not that the fused path ran; the proof that it ran is the op-timing run on Bonsai, which is manual.
- Fix: add a cheap observable, for example a debug counter or a `GGML_CUDA_OP_TIMING`-style note that the conv chain test reads, or a `GGML_LOG_DEBUG` line on a successful in-place match that the test run greps for. Not required for this merge.

## Minor

### 1. The fusion's case coverage is correct, but only the positive cases are tested

- Where: `ggml/src/ggml-cuda/fusion.cu:890-915`, `tests/test-backend-ops.cpp:15263-15271`.
- Scenario (read from the code, no run): the matcher rejects every other view form. `ggml_nelements(gr) == (d_conv-1)*C` with `s0->ne[1] == C` forces `ne[2] == 1`, so a ubatch with several sequences (3D state, `cc->ne[2] != 1`) falls back to the unfused chain, as before the merge. `view_offs % cache->nb[1] == 0` and `view_offs + nbytes(s0) <= nbytes(cache)` restrict it to one whole row. When `build_rs` uses `!from_cache` (the rollback-snapshot path), the view's base is the `states_all` GET_ROWS output, not the cache; the match then fails at the CPY destination check (`r_dst` outside `r_cache`), so the drafter path is not misfired (inference: whether that path ever reaches the conv chain with a view is not shown; the check holds either way). None of these rejections has a test.
- Fix: add two negative cases to `test-backend-ops` (a 3D view of two rows; a view at a non-row offset) that must still pass numerically. Also the case `(3, 64, 4, 512, 1, 1, 3, 2, true)` (in place with `n_rs = 2`) builds a graph the model never builds (snapshots are never in place); harmless, but the comment above the loop could say so.

### 2. `gr->view_src != s0->view_src` is vacuous

- Where: `ggml/src/ggml-cuda/fusion.cu:896`.
- Scenario: `s0` is a RESHAPE of `gr`, and `ggml_new_tensor_impl` flattens view chains, so `s0->view_src == gr->view_src` always. The check cannot fail. It is not wrong, only misleading to a reader who takes it as a safety check. The real guards are the cache shape/type checks and the CPY destination range check.
- Fix: drop it or say in the comment that it is an invariant.

### 3. The two server tests are weaker than their comments

- Where: `tools/server/tests/unit/test_ctx_shift_vision.py:50-70`.
- Scenario: `test_ctx_shift_reprefill_keeps_image` asserts `predicted_n == 1024` and `prompt_n + predicted_n > 512`. The second is implied by the first, so the only real assertion is that generation ran to the end without HTTP 500; that does fail on the old code (the report says 4/4 fail at `37e4b8d8e`), so the test is useful. But it does not check that a shift happened, or that the image was kept (the output text is never inspected), although the name says "keeps image". A shift that dropped the image would pass (inference: with `n_keep = -1` the server keeps the prompt, so this is unlikely today).
- Fix: also assert that the answer starts with the image text, or that `timings["cache_n"]`/the slot's shift count increased, if the server exposes it.

### 4. "Bit-identical" is read from the code, not measured

- Where: commit message of `4d5a18341`, `docs/development/upstream-convergence-2026-12.md` (I1 row).
- Scenario: the kernel arithmetic is unchanged and only the load address of the state changes (`ssm-conv.cu:245`), so the claim is very likely true (inference). The tests compare with the CPU under a tolerance, not fused against unfused bitwise; the report's evidence is identical greedy text in nine answers.
- Fix: wording only, "same arithmetic per element" instead of "bit-identical", or a bitwise fused-vs-`GGML_CUDA_GDN_FUSION=0` comparison once.

### 5. Speed numbers are within noise at three pairs

- Where: the I1 row of `docs/development/upstream-convergence-2026-12.md`.
- Scenario: "the fix is at or above `main` in every round (+0.5 to +1.7 %)" rests on three medians of three, and the round-to-round spread of `main` itself is 0.4 %. A fix that exceeds `main` is not plausible as a real gain (inference: noise or clocks). The conclusion that the loss is gone is supported by the op-timing run, which is the stronger evidence.
- Fix: say "no longer below `main`" instead of quoting a gain.

### 6. `a.cache` means two things

- Where: `ggml/src/ggml-cuda/fusion.cu:1111`, `ssm-conv.cuh:12-13`.
- Scenario: in the gathered form `a.cache` is the base of the cache and `ids[0]*row_stride` selects the row; in place it is the row itself, while `cache_dst` is always the base. The comments say so, and `a.row_stride` is unused in place, so there is no bug. A later edit that uses `a.cache` as the base for something else would be wrong in place only.
- Fix: a separate `state_src` pointer in the args struct.

## Checked and found correct (no finding)

- Read position: the unfused graph reads the view at the CONCAT; the fused launch reads it at the CONCAT. The loop `for (j = in_place ? ic : i_gr + 1; j < ic; ++j)` correctly skips the intervening-writer check because nothing moves. Nodes between the CONCAT and the L2_NORM are still checked against `r_cache`, `r_y`, `r_l2`, `r_w`, as before.
- The `build_rs` "move" CPY (when states are not yet in place) runs before the CONCAT in graph order, so the in-place read after it sees the moved row, in both the unfused and the fused graph.
- Read row equal to write row (`src_row == dst_row`): each thread reads its own channel's window before writing it; same hazard argument as the gathered form with equal ids. The cases `(…, 1, 1, …)` cover it.
- `use_count == 1` on `s0` and the CONCAT-use count `n_cpy + 1` are unchanged; the view `gr` itself may have other readers, which is safe because the cache is not changed before the CONCAT and a reader between the CONCAT and the L2_NORM is rejected by the `r_cache` source-overlap check.
- Empty leftover nodes: the CUDA compute loop skips them through `ggml_cuda_is_view_or_noop` (`ggml_is_empty` is part of it, `ggml-cuda.cu:4131`); the CPU and Vulkan backends skip empty nodes too. The fusion exists only in the CUDA backend and the other backends see the graph unchanged, so nothing there depends on it. The drafter path still builds a GET_ROWS and takes the registered-gather route (`reg.gathers`), including the "not expected" fallback that materialises the skipped gather.
- CUDA graphs: the view offset (`rs_head`) is part of the node properties through the data pointer of `s0`, so a changed row triggers a graph update like any other pointer change; in the gathered form the row moved through the ids contents instead (inference from the node-property mechanism; not run).
- The in-place branch of `ggml_cuda_try_gdn_conv_fused` is guarded by the cheap structural precheck, `ggml_cuda_gdn_fusion_enabled()` and the NVIDIA check before the match, so other CONCATs and other devices are unaffected.
- SYCL: `static std::once_flag` plus `std::call_once` is thread-safe, `<mutex>` is already included at `ggml-sycl.cpp:14`, and the same idiom is used in `ptq1-t2.cpp`. Not compiled here (the implementer says the same). The doc quotes the new text.
- `build_attn_mha` comment: accurate, comment only. `test-kv-tail` ceiling 2e-4: the relative 100x rule carries the check; the "12x below a plain turbo cache" figure is from the implementer's measurements and not rechecked.
- Public diff: no drive letters, local paths, user or machine names, job ids or hosts in any added line (the only URL hits are the Hugging Face test image URL, which follows `test_vision_api.py:270`). Commit authors are the repository's public noreply identity. The docs name hardware classes ("RTX 5080 class card", "GTX 1080") and model names only. The relative link to `reviews/2026-12-upstream-convergence-round2--claude-sonnet-5.5.md` resolves in the fork.

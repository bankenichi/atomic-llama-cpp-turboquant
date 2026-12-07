# Review: 2026-12 Flash-Next runtime round (branch `fix/flash-next-runtime-2612`)

Written by an AI: Claude Sonnet 5.5 (an AI model made by Anthropic), 2026-12-07. The code it reviews was written by an AI agent as well (Claude Opus 5.5). It is committed unedited. The review was read-only: git and file reading only, nothing was built or run. Statements about runtime behaviour are therefore read from the code and from the implementer's report, and inferences are marked as such.

Reviewed: `git diff aa93be10b..7db4d11e5` (8 commits, 19 files, about 880 lines) in the worktree `fnr-2612`, against the implementer's report (`fnr-2612-report.md`) and the round note `docs/development/flash-next-runtime-2612.md`.

## Verdict

**Approve for main.** No blocking finding. I found no wrong result, crash, memory error or race in the changed code paths. The qwen35moe fix and the thread-count fix are correct and narrow, the placement check is conservative (it can produce a false warning, not a false failure), and the conv fusion change is a pure refactor of how the kernel gets its state pointer plus observability. Two should-fix items (a useless function name in the new warning, and CUDA tests that CI cannot run and CTest reports as passed when skipped) and a few minors follow. The public diff has no local paths, drive letters, user or machine names, job ids or hosts.

## Blocking

None.

## Should-fix

### S1. The placement warning is prefixed with the wrong function name

- Where: `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml_cuda_placement_probe::check` (about line 237, the `GGML_LOG_WARN("%s: %s of %.1f MiB on CUDA%d ...", __func__, ...)` call).
- Scenario: `__func__` inside the member function is `check`, so the log line reads `check: device allocation of 789.0 MiB on CUDA0: ...` (or `check: CUDA pool growth of ...`). The round note and AGENTS.md tell users to look for a warning "naming" the allocation and quote `device allocation of 789.0 MiB on CUDA0: the device's free memory dropped by only ...`; a user grepping logs for that text still finds it, but the `check:` prefix is meaningless and will not match a search for `ggml_cuda_device_malloc`. Cosmetic in effect, but the whole point of this feature is that a user can recognise the line in a log.
- Fix: pass a literal prefix (`"ggml_cuda_device_malloc"`) or drop the `%s:` prefix.

### S2. The new CUDA tests cannot run in CI and a skip is reported as a pass

- Where: `tests/test-gdn-conv-fusion.cpp:main` (`printf("no CUDA device: skipped\n"); return 0;`), `tests/CMakeLists.txt` (`llama_build_and_test(test-gdn-conv-fusion.cpp ...)`), `.github/workflows/windows-cuda.yml` (its header states the runner has no GPU and runs only a CPU-only ctest).
- Scenario: the bitwise fused-vs-unfused test and the counter checks in `test_gdn_conv_chain::max_err` only execute on a machine with an NVIDIA device. In CI and on every CPU box CTest lists `test-gdn-conv-fusion` as Passed after doing nothing, so a green 85/85 says nothing about the fusion. The evidence for the fusion is the manual runs in the report (RTX 5080 and GTX 1080), which is fine for this round but is not protection against the next change to the matcher. (`GDN_CONV_CHAIN` in `test-backend-ops` has the same property, as before.)
- Fix: return a skip code (`set_tests_properties(... SKIP_RETURN_CODE 77)` and `return 77`) so CTest shows "Skipped", not "Passed". Not blocking.

## Minor

### M1. A placement warning can be false when another process changes free memory during the allocation

- Where: `ggml-cuda.cu`, `ggml_cuda_placement_probe` constructor and `check`.
- Scenario: `free_before` and `free_after` are two `cudaMemGetInfo` reads around the allocation, with no lock. For an allocation larger than the free memory (the only case that warns, `free_before < size`), another process freeing memory between the reads makes `dropped` smaller or larger than the allocation's own effect. Releasing memory in the window gives `free_after > free_before`, so `dropped` is 0 and a correct on-card placement of a large allocation warns. This needs a large allocation that only fits because another process has just freed memory, so it is rare, and the consequence is a spurious log line. The comment's claim that the check is conservative holds for false negatives only partly: a placement where `free_before >= size` (the partial-spill case of 128 MiB in shared memory that the report measured at 5.5 ms per draft call) is never reported, as the round note says ("allocation time only"). Documented, not a bug.
- Fix: none needed; maybe say in the comment that concurrent frees by other processes can produce a false warning.

### M2. The thread-count default changes for every Windows tool built from `common`, not only the server

- Where: `common/common.cpp:134-160`, `common_cpu_get_num_physical_cores`.
- Read from the code: with a process affinity mask that differs from the system mask on a single-group system, the count becomes the number of cores having at least one logical CPU in the mask. For an unrestricted process the loop is the old one (`GroupCount` per core entry, which is 1), so behaviour is unchanged. `process_mask != 0` and the loop cannot produce 0 for a non-zero mask that is a subset of the system mask. For a job object that limits CPU rate (not affinity) nothing changes. The change is correct for the case it targets; the only point is that it affects `llama-cli`, `llama-bench` and every other Windows tool, which the commit message and the round note state only for the server. The unit coverage is the manual measurement in the report; no test exercises it (it cannot be tested without a mask).
- Fix: none required.

### M3. Commit `0b9d7a5f5`'s message names the thread change as the cause of the slow drafts, which the same round refutes

- Where: commit message of `0b9d7a5f5` ("the MTP draft steps ... took 18-19 ms instead of 1.9 ms in some launches"); the round note (section "Also changed on the way") says the measurement refutes this.
- Scenario: the fork's history is public and permanent; someone reading `git log` or `git blame` for the affinity code is told the wrong cause. The round note corrects it, and the report says the message was corrected in `b43ea1ad1`'s message, but `0b9d7a5f5`'s own message is unchanged (checked with `git log -1`). Rewriting pushed history is not worth it; the doc cross-reference is sufficient.
- Fix: none; or a one-line note in the docs listing the commit as superseded (already done in the round note).

### M4. `test_ctx_shift_vision.py` leaves its log in the temp directory when an assertion fails and hides the server output

- Where: `tools/server/tests/unit/test_ctx_shift_vision.py`, `server.log_path = os.path.join(tempfile.gettempdir(), ...)` and the final `os.remove(server.log_path)`.
- Scenario: with `log_path` set the `ServerProcess` redirects stdout and stderr to the file, so on a failed run pytest shows no server output, and the `os.remove` at the end is skipped by the failing assert, leaving the file under a path named after the test and pid (useful for debugging, but not announced in the failure message). Nothing wrong with the logic: the media-chunk line is printed only after `process_mtmd_chunk` returned 0 (it decodes the chunk on its own, `server-context.cpp:1089` comment), so the count of `media chunk re-encoded` lines is evidence that the image was re-encoded, and `n_keep == prompt_n` plus `len(media) == len(shifts)` test what the comment claims. It is coupled to the exact text of two log lines (`slot context shift, ...` and the new `context shift reprefill: ...`), which is acceptable because the same patch adds one of them.
- Fix: put the log path in the assertion messages, or print the log tail on failure.

### M5. Process-global fusion counters and override

- Where: `ggml/src/ggml-cuda/fusion.cu:826-860`.
- Read from the code: the counters and the override are file-static atomics shared by all CUDA contexts and devices in the process, and the override changes the answer of `ggml_cuda_gdn_fusion_enabled()` (also used by the gather-skip) for every context. This is only reachable through the registry proc addresses, which only tests look up, and the counters add one relaxed-or-seq_cst atomic increment per CONCAT evaluated (per capture with CUDA graphs). No race with a correct outcome is possible; a test that runs two backends concurrently could see mixed counts. No action.

### M6. `GDN_CONV_CHAIN` counter expectations assume every NVIDIA architecture fuses

- Where: `tests/test-backend-ops.cpp`, `test_gdn_conv_chain::max_err` (`fusion_on && expect_fused()` requires the fused counter).
- Scenario: the matcher in `ggml_cuda_try_gdn_conv_fused` also falls back for shared-memory size (`((d_conv - 1 + 2*n_t)*row_len + n_t)*sizeof(float) > 48*1024`) and for concurrent-stream cases. All existing cases are well below 48 KiB (largest: `d_conv 4, row_len 256, n_t 16` is about 36 KiB for the tap window), so they fuse. A future case that exceeds the limit would fail the test with the message "expected fused", which is a clear message, not a silent one. Informational.

## Checked and found correct

- `src/models/qwen35moe.cpp` (graph_mtp): under `embeddings_nextn_masked` the published `t_h_nextn` is the `get_rows(cur, inp_out_ids)` result and the later head norm and LM head still read the same `cur`; unmasked readers get the full `cur` as before. `inp_out_ids` was already used unconditionally by the old code, so no new null path. The regression test compares masked rows with unmasked rows 2 and 5 of the same graph (same arithmetic) and requires rows 0 and 1 to differ (`sep > 1e-2`), so a graph publishing the first rows fails; it tests what it claims, on both models.
- `common/speculative.cpp`: `-td`/`-tbd` now apply to every draft context. `postprocess_cpu_params` in `common/arg.cpp:914-915` copies the target's values into the draft's when `-td` is not given (the default `n_threads` is -1), so with no `-td` the result is unchanged; with `-td` and without `-tbd` the batch value is the target's batch value (inherited by the same function), not -1.
- `ggml/src/ggml-cuda/ssm-conv.cu` and `fusion.cu`: the kernel reads `state_src` or `cache + ids[0]*row_stride`, the new `GGML_ASSERT` makes exactly one form valid, `a.cache_dst` is still the cache base. In the in-place form `s0->data` is the same address as before (`cache = s0->data`). The removed `gr->view_src != s0->view_src` condition was vacuous as the comment says (ggml flattens view chains: `s0` is a reshape of the view `gr`, both have the base as `view_src`); the safety of the in-place form rests on the checks that remain (base has the cache's type and shape, `view_offs % nb[1] == 0`, view inside the base, every CPY destination a whole row inside that same base), and a view of another tensor (the gathered states of the rollback-snapshot path) fails the CPY destination check. The negative test cases cover that and the two-sequence and offset-view forms.
- `ggml_cuda_gdn_conv_candidate` and the counters: a CONCAT that is a candidate is counted exactly once on every path out of `ggml_cuda_try_gdn_conv_fused` (the "not expected" gather-mismatch path included, which also materialises the skipped GET_ROWS before returning false).
- `server-context.cpp`: the new log line's `%zu` arguments are both `size_t`.
- Public content: added lines contain no local paths, drive letters, job ids, user or machine names. Commit authors are the noreply identity. Hardware is named by class ("RTX 5080 class card", "GTX 1080") only, and the one URL is the existing Hugging Face test image.

## One-line verdict

The branch can move the fork's main as is: no blocking finding; S1 (wrong function name in the warning) and S2 (CUDA tests report a skip as a pass and CI cannot run them) are worth a small follow-up commit.

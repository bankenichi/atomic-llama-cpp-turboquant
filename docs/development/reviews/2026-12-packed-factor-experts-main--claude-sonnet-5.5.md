# Review: `feat/packed-factor-experts-main` (head 11546eeab) before it goes onto `main`

Written by an AI model (Claude Sonnet 5.5). Read-only review: git, file reading and the implementer's logs; nothing was built or run
by the reviewer. Date 2026-12-06.

## Verdict

**Fit for `main`, with two conditions** (both process, neither a code change): dispatch the CI workflow for a non-x86 / Windows
CUDA build, and decide consciously about the AGENTS.md exact-model checklist runs, which were not done. I found no Critical issue.
The code is correct as far as I can read it, the accounting against `int/stage3-qwen` checks out, the type id is safe, and
ordinary GGUFs are unaffected apart from diagnostic noise (Minor 1).

## What I verified myself

- **Accounting.** `git merge-tree` of the two non-packed parents of the old line gives the same tree the implementer calls B'.
  `git diff --numstat B' int/stage3-qwen` and `git diff --numstat main tmp/packed-main-ref` are identical for all 59 files (no line-count
  difference anywhere). The reference tree differs from the commit head only by the four comment edits (diff read in full: stage and
  task references removed, one test comment moved, the enum comment) plus `docs/development/packed-factor-experts.md` and the
  AGENTS.md entry. The 40-file difference to `int/stage3-qwen` is the KV exact tail and the later Prism merge commits, which that
  branch never had. Accounting is sound.
- **Type id.** Upstream master `ggml.h` ends at `F8_E4M3 = 43` (`GGML_TYPE_COUNT` 44), `llama_ftype` at 42, gguf-py at 43. The
  Prism branch ends at 145 (`COUNT` 146). 240..245 are free in both. gguf-py (`S1_32 = 245`, `(32, 4)`), `llama.h`
  (`LLAMA_FTYPE_MOSTLY_S1_32_EXPS = 245`) and the traits agree. The collision rule is written down at the enum and in the note.
- **Earlier findings stay fixed.** The type check of the sign and scale tensors (`check_factor_bank_types`), the odd-K and
  large-activation operator cases (scale 2000 and 20000, K = 3488, 3040, 320..992), and the batched-path fix: the F32 compute type
  is forced for S1_32 after every other precision rule in `ggml_cuda_mul_mat_cublas`, so a later rule cannot override it. The
  fusion no longer defers work: it fires at the GET_ROWS only, requires views or no-ops between gather and MUL, and otherwise
  computes unfused.
- **Loader.** Both helpers return false and create nothing when neither bank exists, refuse one bank, read ranks from the file,
  and let `create_tensor` check every other dimension (including u's first dimension against v's rank). Types and rank % 32 are
  checked afterwards. Granite-MoE, OLMoE, qwen35 (dense), qwen35moe (trunk and `load_block_mtp`) and qwen4exp (one lambda that
  loads trunk and MTP block) take the new branch only when the file has factors. `build_moe_ffn` takes the factored branch only
  when `down_exps` and `gate_up_exps` are null and both banks exist; it asserts the other expert pointers are null, uses the
  `u` tensor to decide the host/device placement of the ids, and skips the MoE cache (`llama_moe_cache_layer_experts` returns an empty
  list for such layers, which the cache constructor skips).
- **CUDA.** Mat-vec: one 32-sign block per call, dp4a on exact +-1 bytes, `qi = 1`; any K multiple of 32. Tiled kernel: tile loader
  expands the block into the Q8_0 layout with scale 1; K-tail over-read is covered by the zero padding of the quantized
  activations and the buffer padding of quantized weights. Per-32 int32 sums are at most 32*127. Batch invariance of expert products:
  plain tiling means each output tile sums its whole K range in one block, independent of the other experts' token counts. The
  grid-limit assert change in `launch_mul_mat_q` is correct for both launch orders. The fused gather kernel indexes
  `row = k + U*t` consistently with the RESHAPE, handles the broadcast operand (stride 0), and cannot alias its broadcast input
  (the allocator only reuses same-layout buffers).
- **Non-packed models.** The only shared-path changes: the GET_ROWS buffer probe (identical for 2-D weights), the CPY probe, the
  `GGML_TYPE_COUNT` growth, the case lists, the fusion entry point (see Minor 1), and the `force_tiling` expression (the S1_32
  clause is false for every other type). Nothing else changes for ordinary files.
- **Public-repo rule.** I grepped the whole branch diff and all 15 messages for drive letters, local paths, user and machine
  names, GPU product names, driver versions, task and review references, and private project names: none. The model names that
  appear (Qwen3.6-35B-A3B, the Qwen3.8 MoE architecture name) already exist on `main`. Remaining wording issue: Minor 5.
- **Logs.** The job logs match the report: S1_32 cases 405/405, switches 403/353/351, gathered 49/49 and the negative control 12/49,
  whole suite 24,404/24,404, and in the KLD job "96 fused, 0 left unfused".

## Critical

None.

## Important

1. **Non-x86 and non-NVIDIA builds are unverified; CI was not dispatched.** `ggml/src/ggml-cpu/arch-fallback.h` (the new
   `ggml_vec_dot_s1_32_*_generic` renames in the aarch64, powerpc, loongarch, riscv, s390x and wasm blocks),
   `ggml/src/ggml-cpu/quants.c`, and the compiled-out HIP/MUSA branches were never built. A missing rename means a link error
   on that architecture for everyone, not only for packed models. Fix: dispatch the workflow (or at least an aarch64 and a
   Windows CUDA configure and build) for this branch before merging.
2. **Metal, Vulkan and SYCL `supports_op` are not guarded; the note's "the scheduler runs those ops on the CPU" is not verified.**
   e.g. `ggml/src/ggml-metal/ggml-metal-device.m:2038` (`GGML_OP_GET_ROWS` returns true for every type not on its exclusion list)
   and the MUL_MAT / MUL_MAT_ID paths. If a backend claims support for an S1_32 weight it has no kernel for, a packed file on
   that backend fails at pipeline lookup instead of falling back. Ordinary files are not affected. Fix: either return false for
   `GGML_TYPE_S1_32` in those backends' `supports_op`, or test one packed model there and weaken the sentence in the note.
3. **The AGENTS.md publishing checklist's exact-model runs were not done** (the report says so). The branch touches shared
   files (`ggml.h` enum, `ggml-cuda.cu` fusion entry, `build_moe_ffn`, the buffer probe). The operator suites make a regression
   unlikely, but the checklist exists for exactly this; run it, or record the decision in the merge commit.

## Minor

1. `ggml/src/ggml-cuda/mul-gathered.cu:182` (`count(false)`) and the per-graph and at-exit stderr lines: a GET_ROWS from an F16
   table into an F32 result, whose result is reshaped and then used by something other than a MUL, is counted as "left unfused" in
   models that have nothing to do with packed experts (for example an F16 embedding whose gather is reshaped). Result: stderr noise
   such as "S1_32 scale gathers ... 0 fused, 1 left unfused" for ordinary files, and an `atexit` handler. Not a correctness issue.
   Fix: count and print only when the gather's table has the expert-scale layout (3-D source reshaped to 2-D, ids flattened), or
   only when the model has factored layers.
2. `tests/test-packed-experts.cpp:380-388`: the four refusal checks pass on any load failure (`m == nullptr`), including an
   unrelated one such as a missing file. They would not catch a regression that makes the loader refuse for the wrong reason, or
   lose a specific check. Fix: capture the load error text (a log callback) and match the expected phrase, or assert at least that
   the same file with the defect removed loads.
3. `src/llama-model.h:295` `present()` tests only `v`. With flags containing `TENSOR_NOT_REQUIRED` a file that lacks `u` or a scale
   would give a bank with `v` set and the rest null; the graph then aborts on `GGML_ASSERT(bank.u && ...)` in
   `src/llama-graph.cpp` instead of a loader error. The current callers pass flags 0, `TENSOR_SKIP` or the MTP flags, so I could
   not construct a failing file; make `present()` require all four tensors, or check in the helpers after creation.
4. Batch invariance is documented for expert products in the tiled kernel only. Two things are worth one sentence in the note: dense
   S1_32 `MUL_MAT` (qwen35's dense feed-forward) keeps Stream-K in the tiled kernel, so its K split depends on the batch; and
   the switch from mat-vec (up to 8 columns) to the tiled kernel (9 and more) changes the float summation order of every token.
   The KLD table in the report shows this (ubatch 8 against 512 differs in the third digit). `docs/development/packed-factor-experts.md`,
   the "Expert products in the tiled kernel use plain tiling" bullet.
5. Wording from the originating project leaks into code comments: `src/models/qwen35.cpp:652` ("a packed student's quantized
   blocks"), and references to "the exporter" and "the same student" in `src/llama-factored.h`, `tests/test-factored-model.cpp` and
   `tests/test-packed-experts.cpp`. Not a private name, but a reader of the public repository cannot tell what a student or an
   exporter is. Fix: "a packed model's quantized blocks", "the converter that writes these files".
6. `tools/kld-compare/kld-compare.cpp:164` and `:89`: a NaN in either model's logits gives a NaN KLD (`std::max(NaN, 0.0)` returns
   the NaN), and `std::sort` on NaN is undefined behaviour. This is the failure the tool is most useful for (the earlier batched
   path produced NaN). Fix: map a non-finite KLD to `INFINITY` in `compare_position`, as `compare_captured` already does for NMSE.
7. The mode 2 and 3 selectors of the CPU float reference path match on the tensor name substring `_exps_v` / `_exps_u`, so they
   do nothing for the dense banks (`ffn_gate_up_v`). It is a test and measurement switch and the note does not promise otherwise;
   say so next to the `GGML_S1_32_DOT` description.
8. Commit messages and the note say "for the owner". It carries no personal data, but a public reader gains nothing from it;
   the authorship disclosure alone suffices. Optional.

## Notes on tests

- The operator suite is the strong part: both sides of every dispatch boundary, large activations, odd K, A/B switches, and a
  negative control proving the fusion counter check can fail. The model tests compare against a dense export with a 30x margin
  between the measured error (about 7e-5) and the 2e-3 bound, which would still catch a NaN or overflow, but not a modest accuracy
  regression of the batched path.
- The CUDA model-level and operator tests run only where a CUDA backend is linked; the 80/80 ctest run is CPU-only. Continuous
  coverage of the kernels depends on the manual queue runs recorded in the report.
- Not verified by anyone: compute capability 7.5 to 9.0, expert offload to the host with packed layers, speed on this branch.

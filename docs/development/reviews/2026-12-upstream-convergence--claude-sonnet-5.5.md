# Review: upstream convergence 2026-12 (`integration/upstream-2026-12`, head `057ee438b`)

Written by an AI model, Claude Sonnet 5.5 (Anthropic), as an independent read-only review. It was not edited by a human
before commit. Method: git history and source reading only (no builds, no GPU runs); the merge commit `eb83ed72a` was
compared against both parents and against `main` (`37e4b8d8e`). Claims below that rest on the implementer's test logs
are marked as such.

## Verdict

**Mergeable to `main` once the Important items marked "before merge" are answered; no Critical finding.** The fork-side
resolutions I traced are sound: the exact KV tail is consistently on the new slots, the fusion set is intact, the scale
rules keep the factor banks out, the three fixes are correct, and the AGENTS.md requirements I could check still hold.
The weak point is validation, not code: the primary target stack (Bonsai plus DSpark) and the Pascal card were not run
after changes that touch exactly their paths.

## What I checked and found intact

- **Tail slots.** `GGML_MAX_SRC` is 10, so `src[8]`/`src[9]` fit. All readers go through
  `ggml_flash_attn_ext_has_tail/_k_tail/_v_tail` (`ggml/src/ggml-impl.h`): CPU kernel and its split-KV/tiled opt-outs
  (`ggml-cpu/ops.cpp`), CUDA dispatch, alloc size, support check and the tail pass ops (`ggml-cuda/fattn.cu`), the
  scheduler refusal for non-CPU/CUDA backends (`ggml-backend.cpp:1047`), and both start-up checks in
  `src/llama-context.cpp:794`. A grep of every `src[6..9]` use on FA nodes in `src`, `ggml`, `common`, `tools`, `tests`
  finds no remaining old-slot use. Setter order in `build_attn_mha` (bias, sinks, tail) is right, tail+bias is refused in
  `ggml_flash_attn_ext_add_tail`, and every other `build_attn_mha` call site (deepseek4/41, glm5-next, kimi-k31,
  hy-v4-flash, qwen35, qwen4exp) has its positional arguments in the right place. The upstream KV scales
  (`build_attn_scale_kv_inputs`) act on `k_cur`/`v_cur` before both the cache and tail writes, so the tail stays
  consistent with `q*k_scale`.
- **Fusions.** The 51 `can_fuse`/`can_fuse_subgraph` sites in `main`'s `ggml-cuda.cu` and the 51 in `fusion.cu` plus
  `ggml-cuda.cu` have the same op lists (only the call shape of three generic sites differs); every fusion-related
  identifier of `main` still exists; `ggml_cuda_check_fusion_memory_ranges` is applied at the same sites.
- **Scales.** `TENSOR_NO_SCALE` on all binary-factor bank weights (expert and dense), `is_factor_bank_scale` keeps the
  expert `.scale` tensors on the `GET_ROWS` path, `ggml_needs_scale` is only NVFP4/F8_E4M3, so S1_32 banks never get a
  weight scale attached. The fork's GGUF conversion produces no other stray `.scale` tensor next to a matmul weight.
- **Type ids.** Upstream's enum ends at `F8_E4M3 = 43`, `COUNT = 44` on the upstream parent; 142-145 and 240-245 are
  free; fork `COUNT = 246`. Raw-type 42/43/44 handling in `ggml/src/gguf.cpp` is present.
- **AGENTS.md.** `common/speculative.cpp` is byte-identical to `main`: `LLAMA_CONTEXT_TYPE_MTP` and
  `op_offload = false` (line 4965) hold, and the draft context keeps the target's `n_rs_seq`.
- **Fixes.** `6d01b79c3`, `baffa141e` and `660a862d5` do what they say and have no side effects I could find.
- **Public-repo rule.** The new docs, ledger rows, AGENTS.md lines and the five commit messages contain no drive
  letters, paths, user or machine names, driver versions or private project names. `Flash-Next` is a public model name
  (`conversion/qwen4exp.py`). Hardware wording (RTX 5080 class, Blackwell, Pascal) matches earlier docs.

## Critical

None.

## Important

1. **The primary target stack was not rerun (before merge).** `docs/development/upstream-convergence-2026-12.md`
   "Not verified": Bonsai plus DSpark and the Gemma EAGLE3 stack were only covered by CTest. This is AGENTS.md's
   "primary convergence target", and it combines every area the merge rewrote: the Prism in-place Q4_0/Q8_0 MMA path,
   the qwen35 GDN replay (DSpark verify with a delta-net target), raw gates now off under `rs_replay`, and the moved
   fusions (Bonsai-specific FWHT/MoE-reduce fusions are named in `fusion.cu` comments). Scenario: a regression in
   accepted-draft counts or logits shows up only there. Fix: one GPU run of the Bonsai 27B + DSpark + mmproj stack
   (text, image, a follow-up, and a target sequence past 4096 positions for AGENTS.md item 8) against `main`, same
   prompts, comparing answers and draft counts as was done for Gemma and Qwen 3.6.
2. **Pascal (`sm_61`) was never run.** The merge touched the Pascal DP4A mmvq table, the fork's PQ2_0 ordered mat-vec,
   S1_32 tiling and the Pascal FA rules; only a build exists. The package is ready per the local report. Fix: run the
   operator suite and one model on the second machine before the branch becomes `main`, or state in the doc that Pascal
   is unverified for this release (it already says so in "Not verified"; the release should not ship Pascal binaries
   from it unrun).
3. **The fork's GDN verification kernels are unreachable for delta-net speculation.** `ggml-cuda/gated_delta_net.cu`
   (~1165): a replay op with `keep` (every verify batch of at most `n_pend` tokens, and 1-token decode) runs upstream's
   kernel. `cuda-gdn-verify.md`'s L8V kernel needs more than one snapshot slot (`K > 1`) and replay asserts `K == 1`,
   so for qwen35/qwen4exp/Bonsai it is now dead code; the doc still advertises it, and the "Capabilities not
   preserved" list does not name it. The H200 validation (14 Bonsai artifacts, bytewise) in that doc no longer
   describes the shipped path. Fix: add one line to "Capabilities not preserved" and to `cuda-gdn-verify.md` that L8V
   applies only to snapshot-mode architectures; take one verify-batch timing (8-16 tokens) against `main` for a
   Bonsai or Qwen 3.6 model, since the doc itself admits there is no GDN benchmark.
4. **Raw gates are off for every speculative run on a delta-net target** (`src/models/qwen35.cpp:508`, `!cparams.rs_replay`).
   That is the owner's main configuration (MTP/DSpark on qwen35 family), so the four extra launches per layer and the
   unfused activations apply to the decode path that matters most. Documented, not measured. Fix: measure tokens/s with
   and without speculation on one model against `main`; if the loss is real, either make the replay op accept raw gates
   in the CUDA kernel or accept it knowingly in the doc with the number.
5. **SYCL speculative decoding on Bonsai regresses silently, and its doc is stale.** `docs/backend/SYCL-bonsai.md:34`
   still documents `LLAMA_GDN_REPLAY` (the env switch no longer exists in `llama-memory-recurrent.cpp`), while SYCL now
   refuses replay ops (`ggml-sycl.cpp:9930`) so they run on the CPU. Scenario: an Intel user following that doc gets a
   large slowdown and no log line saying why. Fix: update the table row (no switch; replay ops run on the CPU) and log
   once when a replay op is refused by the SYCL device.
6. **Vision context shift (AGENTS.md item 5) and DSpark >4096 positions (item 8) have no run in the validation table.**
   Image answer and follow-up were checked; shifting a full context with an image in it was not, though the KV cache,
   graph and server files changed heavily (`llama-graph.cpp` +517/-, `server-*`). Fix: run `test_vision_api.py`
   shift cases or the equivalent manual run, and record it in the doc.

## Minor

1. `ggml/src/ggml-cuda/fattn-mma-f16.cuh` (~2257): `static_assert(type_K == type_V)` means the MMA instance set can never
   hold a mixed K/V pair. That is fine today (AGENTS.md item 9, F16 K / Q8_0 V at 576x512, goes through the F16-convert
   path, and `ggml_cuda_fattn_mma_kv_native_supported` requires `K->type == V->type`), but a comment next to the assert
   naming item 9 would stop a later change from "fixing" it. The doc says both CUDA layout tests pass in the whole
   suite; that is the evidence, I did not see the test names.
2. `src/llama-graph.cpp:3457-3487`: an architecture that passes an attention bias with FA and also gets a tail would hit
   the `ggml_flash_attn_ext_add_tail` assert (abort) instead of a graceful refusal. Only the iswa path carries a bias
   today and the iswa path has no tail, so it cannot trigger now; a start-up refusal in `llama-context.cpp` next to the
   head-size check would make it safe against a future model.
3. `baffa141e` (`src/llama-graph.cpp:~636`): the guard tests both replay tensors for `buffer == nullptr`. It also hides
   the case where a recurrent head with real PLE-conv state keeps `rs_replay` but its graph writes no pending columns
   (draft context of a separate qwen4exp head): after a rollback in the draft context the conv history is not replayed.
   This affects draft quality only, never the target's output, and the measured 143/152 acceptance suggests it is
   harmless; a one-line comment stating that the draft context does not depend on replayed conv state would document it.
4. `tools/server/server-common.cpp` (`6d01b79c3`): if the text-search fallback finds a different count than files, `segs`
   is left in the search-all state before the throw. It throws anyway, so there is no wrong behaviour; clearing `segs`
   in that branch keeps the function easy to reason about.
5. Test fixtures for `test-kv-tail` were changed to generator weights 0.03/0.12 because the merged generator makes
   models about 10x more KV-sensitive. The reasoning (both binaries on both fixtures) is sound; record the old and new
   check margins in the test file header so a future fixture change is a conscious one.
6. The operator suites were not rerun at the three fix commits. The fixes do not touch ggml code, but `660a862d5` and
   `baffa141e` are in the start-up and graph path of every model; one CPU CTest run at `057ee438b` is cheap.
7. Dead code: the CPU and SYCL `GGML_OP_GATED_DELTA_NET_REPLAY` kernels and `ggml_gated_delta_net_rows` are retained
   but unreachable from the graphs. Note this in `ggml.h` next to the declarations so nobody builds on them.

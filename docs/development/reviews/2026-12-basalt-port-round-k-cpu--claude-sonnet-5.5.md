# Review: round k (CPU-only), commits a3b15af19 and 18b087c9a^..4aba93b40

This review was written by an AI model (Claude Sonnet 5.5). It is a read-only review: I built nothing, ran no tests and used no GPU. I read the diffs and sources, ran `git diff`, `git show`, `grep`, a scratch byte-comparison script against the Basalt v0.7.2 source, and `python -I scripts/check-fork-hooks.py`. Line numbers refer to the worktree at `4aba93b40` (detached).

Commits covered: a3b15af19, 18b087c9a (mmqprompt), 4119f4896, fa301a175 (moe-cache refactor and loan/refill), 63bbcedf1 (`--spec-draft-cum`), 4aba93b40 (`LLAMA_HOST_TIMING`).

## Summary

- Blockers: 0
- Should fix: 3 (S1 to S3)
- Minor: 11 (M1 to M11)
- Notes: 6

Nothing found that would change default behaviour. The default paths are intact: `LLAMA_MOE_CACHE_LOAN_REFILL` unset, `GGML_CUDA_BASALT_ON` without `mmqprompt`, `--spec-draft-cum` off, `LLAMA_HOST_TIMING` unset. The "Should fix" items concern the opt-in paths. The opt-in paths that need a GPU run are listed under "Not checked".

---

## Should fix

### S1. mmqprompt walk has no upper bound on transient pool memory

- `ggml/src/ggml-cuda/basalt-experts.cu:636` (`gu` pool allocation) and `:657` (`h` pool allocation), in `basalt_experts_mmq` (starts at `:597`).
- Evidence: the gate/up output `gu` is sized P x 2 x FF floats and `h` is P x FF floats (plus the sort scratch). They come from `ggml_cuda_pool_alloc`, i.e. ggml-cuda's growing pool, not from the scheduler's reserve.
- Why it is a problem: nothing caps P and nothing falls back to ggml-cuda when the allocation would be large. At a 16k ubatch with K = 8 routed slots and FF = 512, the GU buffer alone is about 512 MiB and H about 256 MiB. The design doc (`docs/development/basalt-port.md:1188`, "Risks still open") only discusses a 4,096-token ubatch. On a 16 GB card shared with the desktop (the project's own constraint) a pool growth failure is an abort, not a fallback.
- Suggested fix: add a byte cap in `basalt_mmqp_find` (return 0 above it, so ggml-cuda handles the node), or slice the walk over token ranges. Also state the cap in the doc.

### S2. `fits` is checked against `n_ff` rows, but the plan may run a `2*n_ff`-row product

- `ggml/src/ggml-cuda/basalt-experts.cu:523` (the `fits` calls) against `ggml/src/ggml-cuda/basalt-mmq-prompt.h:180-183` (`basalt_mmqp_plan`, the `one_gu` decision).
- Evidence: `basalt_mmqp_plan` runs adjacent, non-merged pack/blob gate+up as one product of `2*n_ff` rows. The check at `:523` is made with `n_ff` rows. Basalt's `mmq::fits(type, w_rows)` selects the "fallback" tile configuration when `w_rows % 128 != 0`.
- Why: when `n_ff` is a multiple of 64 but not of 128 (n_ff = 64 x odd) the single `2*n_ff` product is 128-aligned while each half is not (or the reverse for other layouts), so the config that was checked is not the config that runs. In Basalt that mismatch can reach an abort ("J_best=0" path). The case is rare, which is why this is "should fix" and not a blocker.
- Suggested fix: compute the plan first and call `fits` on each product's actual row count (the plan's `rows`), or refuse when the two answers differ.

### S3. Draft-cum `accept()` ignores `is_other`, and `cum_probs` is not cleared when a draft is discarded

- `common/speculative.cpp:4251` (`accept(seq_id, n_accepted, bool /*is_other*/)`), `:4245` (the `n_min` clear), `:4256-4261` (`observe`). Dispatcher: `common_speculative_draft` at `:5986`, `common_speculative_accept` at `:6089`.
- Evidence: `common_speculative_accept` calls `impl->accept(..., false)` on `impl_last` and `accept(..., true)` on the other active impls. The MTP implementation names the argument `/*is_other*/` and ignores it. When the `n_min` clear empties the result (`:4245`), `cum_probs` is left as it was; likewise when a different implementation's draft wins the dispatcher (first non-empty wins).
- Why: with more than one drafter active (for example an ngram drafter plus MTP), `observe()` can be fed another drafter's `n_accepted` against the MTP drafter's leftover probabilities. That corrupts the adaptive threshold (it moves toward 0.25 or back to 0.35 for the wrong reason). Effect is on speed only, since drafts are verified, but it defeats the adaptation.
- Suggested fix: `if (is_other) return;` in the MTP `accept`, and `cum_probs[seq_id].clear()` wherever the draft result is discarded (the `n_min` clear and any early return after probabilities were recorded).

---

## Minor

### M1. LLAMA_HOST_TIMING "alloc" bucket is mislabelled

- `src/llama-context.cpp:2408` (`ggml_backend_sched_reset`), `:2424` (`t_hb` set after `build_graph`), `:2437` (`t_ha`).
- Evidence: the commit message and `docs/development/basalt-port.md:1056` describe the buckets as graph build / scheduler reset and allocation. In the code `res->reset()`, `ggml_backend_sched_reset` and `build_graph` all fall before `t_hb` is taken, so they are in the "build" bucket (`t_hb - t_h0`). When the graph is reused (`n_reused`), `can_reuse` time falls into the alloc bucket.
- Fix: move the timestamp, or rename the buckets in the doc and the report line (`:2123`).

### M2. `n_ubatch` also counts encoder-path calls

- `src/llama-context.cpp:2577` calls `process_ubatch` from the encoder path, so `n_ubatch` counts it, while `n_decode` and `out_ms` do not. The per-ubatch averages (`/nu`) are therefore not comparable with the per-decode ones (`/nd`) for encoder models. Fix: count only in the decode path or label it.

### M3. "Graph build, allocation and preparation make no CUDA calls" is unverified

- `docs/development/basalt-port.md:1056`. The preparation window includes `ggml_backend_event_wait` and `memory->init_batch`, which may issue CUDA work, and graph allocation for a changed graph can allocate device memory. The doc should say "subtract the CUDA-call time measured by nsys from all six parts" instead of asserting it.

### M4. Hook-coverage gaps in `docs/development/fork-hooks.tsv`

The checker passes (481 rows, 0 FAIL), but some new behaviour is guarded weakly:
- The `LLAMA_MOE_CACHE_LOAN_REFILL` row is satisfied by the getenv alone. The call sites `trade_loan(` and `refill_loan(` in `stream_begin` (`src/llama-moe-cache.cpp` around 2493-2514) could vanish after a merge unnoticed.
- No row for the `begin()` reset of `cum_adapt` (`common/speculative.cpp:3633-3639`).
- No row for the `host_t.report()` call in the destructor (`src/llama-context.cpp:772-773`).
- No row for the mmqprompt dispatch in `try_experts` (`basalt-experts.cu:691`). The file is fork-owned, so the risk is low.

### M5. `--spec-draft-cum` is silently ignored in `chain_mode` and with non-MTP drafters

- `common/speculative.cpp:3510-3522` (chain refusal reasons) and `:4010` (chain_mode returns before the cum code). `LLAMA_MTP_CHAIN=1` with `p_min == 0` enables `chain_mode`, and `--spec-draft-cum` then has no effect and no warning. The same is true for a non-MTP drafter. Add draft_cum to the refusal reasons or log a one-line warning.

### M6. Shared `basalt_experts_pattern` runs the private/fuse check first on the default path

- `ggml/src/ggml-cuda/basalt-experts.cu:181` (extracted pattern) and `:277` (private/`ggml_can_fuse_subgraph_ext` check). Every MoE chain of any weight type now runs this check before the type tests. The result is the same; only the cost and the order of `GGML_CUDA_BASALT_LOG` skip messages change. Negligible, noted for completeness.

### M7. "Outputs stay exact" is too strong

- `docs/development/basalt-port.md:1293` and the commit message for 63bbcedf1. The drafts are verified by the target, so accepted tokens are target-verified. But the fork's own note on `auto_len` (`common/common.h:358-364`) says changing the draft window length can alter greedy texts at near-ties (batch-size numerics). The same applies here. Suggested wording: "tokens are target-verified; texts are not guaranteed bit-identical across window sizes."

### M8. Test coverage gaps

- No test for the `speculative.cpp` glue (stop index, `begin()` reset). `tests/test-draft-cum.cpp` is header-only.
- `tests/test-basalt-mmq-prompt.cpp` covers only the CUDA-free decision, plan and scales. The construction of `basalt_mmqp_req` in `.cu` (act_q8, scales_ok, layout checks, `q.scale[1] = q.scale[0]` for merged) is untested on CPU.
- The new `test_moe_blob` cases in `tests/test-backend-ops.cpp` compare CPU with CPU unless run on the card with `GGML_CUDA_BASALT_ON=mmqprompt`.
- No golden test pins the default `plan()`/`victim()` order across the cache refactor (the struct diff shows it unchanged, but a test would keep it so).

### M9. Probabilistic drafting uses top-1 probability

- With probabilistic sampling, the rule uses `cur_p->data[0].p` even when the sampled id differs. This matches the existing `p_min` behaviour, but the bin tables (`draft_cum_acc`) are calibrated for greedy drafting. Mention in the doc.

### M10. Global alias in a header and external linkage

- `src/llama-moe-cache-lru.h` declares `namespace llama_moe_loan = basalt::models::qwen4exp::serve;` at global scope, and `moe_cache_lru` moved from an anonymous namespace to external linkage. Both are header hygiene / ODR concerns. Suggest putting the alias inside a project namespace and keeping the struct in an anonymous or `llama_moe` namespace unless another translation unit needs it (the test does).

### M11. `loan_first` deviates from Basalt's `loan_plan` without a `PORTED.md` note

- `src/llama-moe-cache-lru.h` `loan_first` returns -1 / chunk 0 where Basalt lends what fits. The deviation is declared in a comment and in the doc, and the function is dead code until the card work, but it is not mentioned in `src/basalt/PORTED.md`. Add one line.

---

## Notes

1. The `ggml-basalt-prompt-attn` compile-only target is added to every Basalt-enabled build; it costs build time and the QSA kernels are unlinked and unused.
2. The new flags and environment variables (`--spec-draft-cum`, `LLAMA_ARG_SPEC_DRAFT_CUM`, `LLAMA_MOE_CACHE_LOAN_REFILL`, `LLAMA_HOST_TIMING`, `GGML_CUDA_BASALT_ON=mmqprompt`) are documented only in `basalt-port.md`, not in `AGENTS.md` / `performance-features.md`, where `--spec-draft-auto` is.
3. `draft_cum_cpu_mb()` is never set by the fork, so the threshold scale is always 1.0 (the scale ramp is tested but unused).
4. The mmqprompt activation check does not call `ggml_cuda_should_use_mmq`. With `GGML_CUDA_FORCE_CUBLAS` or a pre-Turing build ggml's own path would not be MMQ, so numerics would differ. Basalt devices are Blackwell, so low risk.
5. There is no alignment check on `x->data` or the weights beyond type-size multiples.
6. There is no validation that expert ids are below E (the same contract as ggml's own MMQ path).

---

## Checked and found correct

1. **Checkout and checker.** `git checkout --detach 4aba93b40`. `python -I scripts/check-fork-hooks.py`: "481 rows checked on working tree: 466 required ok, 0 FAIL, 15 known-loss still lost, 0 known-loss restored; orphan files: 0 warnings, 5 known". The new rows (468-478) pass.
2. **Scope 1, default path is behaviour-preserving.** I diffed the old anonymous-namespace `moe_cache_lru` (saved from fa301a175^) against the new struct in `src/llama-moe-cache-lru.h` (486 lines). The only differences are the `lent` vector, `lent.clear()` and `lent.push_back({key_of[s], s})` in `lend`, plus the new methods `trade_before_lend`, `refill`, `slots_for_bytes`, `loan_first`. Every new call in `llama-moe-cache.cpp` is guarded by `loan_refill` (getenv at 2325-2328; `stream_begin` at 2493-2514).
3. **Scope 1, loan/refill ordering.**
   - `admit_wait(g)` runs before trade/lend.
   - The trade copies (`copy_slot`, slot-to-slot `ggml_backend_tensor_copy_async`) sit on the compute stream before `ev_fence`.
   - The admitter's `submit()` records an event on the compute stream and the worker waits for it, so refill uploads are ordered after earlier graphs.
   - `slot_batch`/`done` gating means a slot is readable only once its batch is done.
   - `stream->drain()` runs before `give_back()`.
   - `refill` skips an expert cached elsewhere and a slot already filled. `class_of` is safe because every cached occupant has crf >= 1.
   - The `blob_bank` shape `[stride, 1, slots]` makes `copy_slot` correct.
   - `stream_begin` runs before `hosted_begin` (`llama-context.cpp:3936-3937`).
4. **Scope 1, tests re-derived by hand.** `tests/test-moe-cache-loan.cpp`: `test_trades` (hot 5<->cold 0, hot 4<->cold 1; refill order 1 then 0) and `test_refill_skips` agree with my recomputation.
5. **Scope 2, ports claimed unchanged.** A scratch script (outside the repo, CRLF-insensitive) compared the fork files with Basalt v0.7.2: `loan_moves.hpp/.cpp`, `shared_names.hpp`, `qsa_prompt_attn.cu`, `qsa_prompt_attn_body.inc`, `fwht256.cuh`, `qsa_prompt_attn.hpp`, `qsa_decode_attn.hpp`, `qsa.hpp`, `kv_q8/q4/k8v5/stream.hpp`, `shape.hpp` are byte-identical apart from the three-line provenance header; the headers carry the commit `c696074aa19b348df8efcdf2ce5da31f3a61293e` and "Changes in this port: none", and `src/basalt/PORTED.md` has matching "none" rows.
6. **Scope 2, `draft_cum.hpp`.** It differs from Basalt only in the header, the dropped `#include "basalt/core/diag.hpp"`, and two `exp_flag("cum_scale", 1.0)` replaced by `1.0f /* ... */`. All three are declared in the header and in the `PORTED.md` row (line 349). `licenses/THIRD_PARTY_LICENSES-basalt` is identical to Basalt's and keeps the ninfer credit.
7. **Scope 3, mmqprompt default path.** Off unless `GGML_CUDA_BASALT_ON=mmqprompt`. `try_experts` (`basalt-experts.cu:691`) tries `basalt_experts_find` first and the mmqp matcher only if that fails and the opt-in is set. Every refusal returns 0, so ggml-cuda handles the node. A grep of the diff found no architecture or model-name dispatch.
8. **Scope 3, mmqprompt correctness by reading.** `act_q8` uses the same `ggml_cuda_mmq_get_prec_src1` as ggml. GGUF scales come from the scale tensors (the loader derives `ffn_*_exps.scale` from blob tails, `src/llama-basalt.cpp`). Basalt's `swiglu` applies s_down to H, and the split (`interleaved = false`) layout is right for native layouts. The argument orders of `moe_sort`, `quantize` and `swiglu` match Basalt's headers. `read_past != 0` is refused, the 512-expert `moe_sort` limit is checked, and the pool buffers live as long as the launches that use them.
9. **Scope 4, draft-cum values recomputed by hand** (at least three required; all of the following match the test):
   - keep products 0.96, 0.7584, 0.447456, 0.26399904 against threshold 0.35: stop at j = 3;
   - adapt: expected 1.7184, observed 2, ratio 1.1639, threshold goes to 0.25; the second window (observed 1.94, expected 3.385248) takes it back to 0.35; the low case (expected 0.12 < 0.5) leaves it alone;
   - scale ramp: 2.3 MB gives 1.25, base 0.4375;
   - `draft_rule_chance(0.8, 0.9)` = 0.871399, keep j = 0,1 true and j = 2 false, `window` = 3;
   - `DraftRuleAdapt` hist[0..2] = 0.772727, 0.545454, 0.705882, and 0.624060 / 0.491159 after the second window;
   - `cost(3)` = 5.726496, `cost(1)` = 4.273504.
10. **Scope 4, glue.** `begin()` resets `cum_adapt` (3633-3639), `draft()` initialises it (4026-4034), the stop rule is `!cum_adapt[seq_id].keep(probs.data(), probs.size()-1)` with `pop_back` (4169-4183), the n_max cap is applied (4197-4202), and `observe` is fed from `accept` (4256-4261). Flag parsing (`common/arg.cpp`, env `LLAMA_ARG_SPEC_DRAFT_CUM`) and the `common.h` member agree.
11. **Scope 5, LLAMA_HOST_TIMING when unset.** `host_on` is false, so there are no `ggml_time_us` calls and no behaviour change. The timers sit at `llama-context.cpp:2386-2388, 2398, 2424, 2437, 2463-2467`; the `decode` side at `2780, 3035-3036, 3281`; the report in the destructor at `772-773`.
12. **Scope 6, bookkeeping.** Hook rows pass the checker. The doc design sections (c at about 1161, d at about 1229, e at about 1284) match the code for what I could read; the exceptions are M3, M7 and the claims in S1.
13. **Scope 7, public-repo hygiene.** I scanned the diff of `a3b15af19^..4aba93b40` for drive letters, user names, machine names, home-directory paths and personal e-mail addresses. Nothing found. The only hit was the word "owner" in a doc sentence (`The owner's int8 tensor-core read...`). That is not a path or an identity, but it may be worth rewording to "the project's" since the repo is public. The commit author is the GitHub noreply address.

---

## Not checked

- **Compilation** of any `.cu` or `.cpp` (no builds allowed), and whether the fork's CUDA build target list includes every new file.
- **Basalt MMQ internals** (`mmqp::Context`, tile loaders, `mmq::load`). I checked only the fork's use of their interfaces.
- **Server `begin` calls** for every new request: I saw only the call sites (`server-context.cpp:4338`, `5586`) and did not trace all request paths.
- **Inventory-doc counts** beyond what the checker verified.
- **Multi-stream interaction**: the "stream plan" scratch use against the Basalt `Context` scratch.

Items that need a GPU run to decide (none were run):

1. **CUDA-graph capture with mmqprompt.** `ggml_cuda_mul_mat_id_needs_sync` is false for MMQ on NVFP4/MXFP4, so a repeated identical prompt ubatch may be graph-captured. The first launch of `mmqp::Context` (tile loading, once-per-size `cudaMalloc` scratch, a sync inside `mmq::load`) could break capture or leave a stale scratch pointer. Deciding run: `GGML_CUDA_BASALT_ON=mmqprompt` on a model with an NVFP4 pack, prompt of identical ubatches twice in a row, with CUDA graphs enabled, checking for capture errors and equal logits.
2. **mmqprompt numerics and layouts.** `test-backend-ops` MoE cases (CUDA against CPU) with `GGML_CUDA_BASALT_ON=mmqprompt`, for NVFP4 and MXFP4, merged and split gate/up, and a case with `n_ff = 64 x odd` (S2).
3. **Memory behaviour (S1).** A prompt at the largest ubatch with `nvidia-smi`/peak pool size logged.
4. **`LLAMA_MOE_CACHE_LOAN_REFILL=1`.** Trade/refill correctness (logits against the default path), KLD unchanged, refill cost per layer.
5. **`LLAMA_HOST_TIMING=1` with nsys**, to settle M1 and M3.
6. **`--spec-draft-cum`.** Acceptance rate, tokens/s, and the S3 scenario (MTP plus another drafter).

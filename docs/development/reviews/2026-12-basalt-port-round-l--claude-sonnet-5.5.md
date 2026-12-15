# Review: basalt port round L, commits 53e112a8f..7c8224f0f

This review was written by an AI model (Claude Sonnet 5.5) as a read-only review: nothing was built, no test was run and the GPU was not used. What I did: read the round's documentation (`docs/development/basalt-port.md` Round L sections and the card-smoke list, `src/basalt/PORTED.md`, `docs/development/fork-hooks.tsv`); read the diffs of 85c493bfa, a4978512d, 1efdd2e44, 189aee1c4, a8c759bcd, c52a7f820, b40ae27c2, 23a9b1887, 51bbfb33c, 2c0b0a1f1, c730d12da, bb071e3bd, 7c8224f0f and 3516d547f, with the surrounding code (the MoE cache loan, the elastic manager, the allocator, `decode`/`process_ubatch`, the DFlash drafter, the server); skimmed 0e61910e6 (the "cum" to "cumulative" rename); and grepped the hook tables for each new site. Basalt's vendored sources under `src/basalt/` hold only a subset of what this round says it follows: `dflash2_vocab.hpp` and `draft_cum.hpp` are there, but the pieces behind the elastic figures, the tap rows, `plan_lend` and the loan's return are not, so for those I could only check internal consistency, not fidelity (see N1). Every finding below was checked against the code at the lines quoted; none is a measured result.

## Summary

- Blockers: 0
- Should fix: 4 (S1-S4)
- Minor: 8 (M1-M8)
- Notes: 4 (N1-N4)

I found no crash, lifetime or ordering bug in the lent-buffer path, the kept shape graphs or the DFlash2 ports that I could confirm from the code. The loan's state machine (lend, pause, return) is consistent on every path I traced, and the default path is unchanged except for the points in S1 and M1. The four Should-fix items are a default-path stderr line, a regrow that leaves no margin, lazily allocated buffers after the final settle, and the way the guard's regrow was sized.

## Blockers

None.

## Should fix

### S1. The prompt-batch line prints by default, on every prompt batch

`src/llama-context.cpp:4039-4060` (`struct pb_line`, from 51bbfb33c). The destructor is

```
~pb_line() {
    if (n_tok <= 64) { return; }
    ...
    fprintf(stderr, "llama_context: prompt batch: %zu tokens, %lld graphs built ...
    fflush(stderr);
```

There is no switch. Every `llama_decode` of more than 64 tokens, in every build and for every user (server, perplexity, a draft context's prompt), now writes and flushes a line, and `process_ubatch` takes two more clock reads per ubatch (`t_compute_us`). The commit says the line is "part A's measure" for the job, but the rule for this round is that every switch is off by default and leaves the default path unchanged; this one is neither a switch nor off. A perplexity run of thousands of 2k batches writes thousands of lines, and the flush is a syscall on the prompt path.

Fix: gate it (for example on `LLAMA_HOST_TIMING`, which the same commit already uses for the PLE parts, or on a new `LLAMA_PROMPT_BATCH_LINE`), keep the counters, and print the line at exit or every 2^k batches as the other counters do.

### S2. The guard's regrow takes the whole room and leaves no margin, so it can oscillate

`src/llama-elastic.cpp:455-470` (`llama_elastic_kv::guard`, 85c493bfa):

```
if (n_guard_yields > n_guard_regrows && r >= (LLAMA_ELASTIC_GUARD_HYST_MIB << 20) && ...) {
    ...
    if (!cache->elastic_grow((size_t) (mapped + r), e)) {
```

The hysteresis (256 MiB) is only the trigger; the regrow then maps all of `r`, leaving exactly the reserve free. The final settle documents why that is not enough: after its own regrow "the refill itself takes about 285 MiB that the room it was sized from still showed", and `settle()` therefore reads the free memory again and calls `give_to_reserve` (23a9b1887, `src/llama-elastic.cpp:295-310`). The guard's regrow has no such second read. If the guard's regrow refill allocates as the settle's did, the next check (the next prompt batch or at most 64 decode calls later) finds the card about 285 MiB below the reserve and yields the same granules again, followed by another regrow once the room is back: a yield/regrow cycle every few dozen calls, each costing a drain, an unmap or map and an expert refill upload. Even without the refill allocation, a regrow to exactly the reserve means that any movement of the desktop's memory by a few tens of MiB triggers a yield, which defeats the purpose of a 256 MiB hysteresis. This is not measured; the doc's "min free VRAM" arms would show it as a high `guard yields`/`guard regrows` count.

Fix: regrow by `r - HYST` (keep the hysteresis as headroom), and after the regrow read the room again and give back any shortfall exactly as `settle()` does (`give_to_reserve`). Add the counts to the arm's pass criteria.

### S3. Kept shape graphs allocate their compute buffers after the final settle

`src/llama-context.cpp:2699-2725` (`mtp_chain_entry_for`, c52a7f820). A new entry creates a scheduler with `ggml_backend_sched_new(...)` and never reserves it, so its compute buffer is allocated at the entry's first decode. With `LLAMA_SHAPE_GRAPHS=draft,verify` the target gets up to eight verify entries (row counts 1-8) and the drafter up to 16 rows times its kinds, each with its own compute buffer, created lazily during serving. `vram_settle_final` (85c493bfa) runs `sched_reserve()` for the main schedulers only and prints "N MiB of VRAM free with everything loaded", so this memory is not in that figure. This is the class of failure that 85c493bfa and 23a9b1887 were written to remove (allocation after the settle, then the cache gives back under the guard). The doc's shape-graph row reports reuse counts only, not the memory.

Fix: reserve the entries that will be used (verify 1..n_max+1, the drafter's kinds) before `vram_settle_final`, or at least count their buffers in the "free with everything loaded" line (for example by warming each entry once in the server's warm-up). Also note the entry cap: `mtp_chain_cache.size() >= (... ? 40u : 16u)` clears the whole cache with `synchronize()`; a drafter with three kinds and up to 16 row counts can exceed 40 and then rebuilds every entry, which would show as the reused count falling, not as an error.

### S4. `--spec-draft-cum` and `LLAMA_ARG_SPEC_DRAFT_CUM` were renamed without an alias

`common/arg.cpp` in 0e61910e6 replaces `{"--spec-draft-cum"}`/`{"--no-spec-draft-cum"}` and `set_env("LLAMA_ARG_SPEC_DRAFT_CUM")` with the `cumulative` names. The commit is described as a pure rename, but it removes a public flag, its negation and its environment variable. Any launch script, job file or harness regex that names the old flag now fails at parse time (an unknown flag is an error in `common_params_parser`). The same commit also renames a local in `tools/server/server-common.cpp` (`cum_sum` to `cumulative_sum`, lines 2146-2201) although its own message lists "cum_sum in server-common.cpp's generic path" among the upstream hits it left alone: that is an upstream-owned file touched for a cosmetic local and adds a merge conflict for no gain.

Fix: keep the old spellings as aliases (the argument table takes several names per option; env var likewise), say so in the hooks row, and revert the `server-common.cpp` hunk.

## Minor

### M1. Opt-in switches print nothing when unset

`LLAMA_PROMPT_LEND` (`src/llama-context.cpp`, constructor, only the `ON`/`OFF (reason)` line from `pp_setup` and only when the variable is set), `LLAMA_PLE_AHEAD` (`ple_ahead` block: the line is inside `if (e != nullptr && atoi(e) != 0)`), `LLAMA_QSA_IDS`, `LLAMA_SHAPE_GRAPHS` and `LLAMA_CRASH_TRACE` print an ON line or an OFF-with-reason line only when the variable is present. The round's rule is an ON/OFF line at load for each switch. `LLAMA_ELASTIC_KV_SLOTS` and `LLAMA_MOE_CACHE_LOAN_REFILL` (7c8224f0f) do print OFF. An arm that requires "OFF" for its control, or a reader of a log, cannot tell "off" from "this build predates the switch". Print the OFF line unconditionally, as the other two now do.

### M2. `LLAMA_MOE_CACHE_LOAN_REFILL` now prints a line in the default path

`src/llama-moe-cache.cpp:2943-2948` prints `the loan's trades and refill ... OFF (a ring's lend gives its slots back empty; ...)` whenever prefill streaming is set up, on stderr, by default. That is the intended ON/OFF line, but together with M1 it makes the set of switches inconsistent; and the "OFF" text claims "the lent prompt path refills them", which is only true with `LLAMA_PROMPT_LEND`. Reword to say so.

### M3. Context rows read the target's head even when the drafter has its own head

`src/llama-context.cpp:3114`: `ggml_tensor * head = tgt ? tgt->output : nullptr;` and `src/models/dflash.cpp` (`build_logits`) takes the context rows from `llama_get_model(cparams.ctx_other)->output`, while the listed tokens are scored with `get_lm_head()`, which returns the drafter's own `model.output` when it has one (`src/models/dflash.cpp:459-461`). `draft_ctx_rows_enable` does not check that `model.output == nullptr` or that the two heads hold the same rows. For the pack drafter the head is built from the target's int8 rows (Q8_0 of scale 1), so the values agree up to the Q8_0 round trip; for a drafter GGUF with a retrained or differently quantized head the listed and context logits would be on different scales and the context rows would be favoured or suppressed without any message. Add the check (or log which head each side reads).

### M4. A forward gap past the drafter's window is not handled with tap rows

`common/speculative.cpp:3535` (`can_reuse_prefix`): with `tap_rows` it returns true for any resume position. `prepare_window` restarts the window only for `target_begin < windows[seq_id].origin` (the rewind). A resume past a non-empty window (`target_begin > origin + next`, for example a slot whose last request ran without the drafter, or a window that lags a cached prefix) still reaches `common_speculative_draft_window_plan_make`, where `target_begin > absolute_next` returns false (`common/speculative.cpp:5751`), so the drafter is off for the request: the same symptom a4978512d fixed for an empty window. Before the switch, `can_reuse_prefix` returned false there and the server re-read the prompt. The CPU check covered a resume inside the window (512 cached tokens). Extend the empty-window rule of a4978512d to "next > 0 and target_begin beyond the window" when tap rows are on, and add a case to `test-dspark-legacy`.

### M5. The crash trace prints only the first four first-chance exceptions

`src/llama-crash-trace.cpp:81`: `if (name == nullptr || InterlockedIncrement(&llama_crash_n) > 4) return EXCEPTION_CONTINUE_SEARCH;`. The comment says "an exception some code expects and handles is printed too, so the last one before the end is the one that counts", but only the first four are printed. A process that takes four handled access violations or in-page errors early (a guarded probe, a delay-loaded module) prints nothing for the crash that matters. Count only exceptions that reach the unhandled filter as well, or keep a ring of the last N and print it from `SetUnhandledExceptionFilter`; a stack overflow also cannot run `SymInitialize` and `StackWalk64` on the faulting stack, so run the walk on a pre-allocated thread or print only the address for that code.

### M6. PORTED.md's hooks table has no row for three new upstream-file sites

`docs/development/fork-hooks.tsv` has rows for them (lines 836-837 `GGML_CUDA_VRAM_TRACE`, 839 `elastic_kv->guard(`, 840 `LLAMA_ELASTIC_GUARD_HYST_MIB`), but `src/basalt/PORTED.md` has no row for `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_vram_trace_log`, `g_cuda_vram_node`, the placement probe's `traced` path), none for the decode guard call in `llama_context::decode`, and none for `LLAMA_GRAPH_MEM_REPORT=2` beyond the level-1 row. The rule is a row in both. The `vram_settle_final` row (PORTED.md line 794) lists `settle`, `guard` in its function column but none of its identifiers is `guard(` or `LLAMA_ELASTIC_GUARD`.

### M7. Unused-state and counting details in the lent path

- `src/llama-context.cpp` `pp_lend_bytes`: when the cache cannot lend, the buffer is allocated by the base type (`ggml_backend_lend_buft_alloc_buffer` falls through to `ggml_backend_buft_alloc_buffer(l->base, size)`), possibly several GiB, and freed and allocated again at every batch because `pp_batch_end` releases the type's buffers. This happens past the VRAM budget and outside `vram_settle_final`'s figure; `pp_plan` should make it rare, but the fallback should refuse the chunk (return an alloc failure that makes `decode` retry at `n_ubatch`) rather than allocate. It is counted (`pp_short`) and printed once, which is good.
- `pp_report` prints "%lld not lent" as `pp_short` but `pp_short++ == 0` in `pp_lend_bytes` is the only place it is incremented, so it counts only requests that failed to lend; the label is right, the doc line in `basalt-port.md` ("chunks ... non-zero") should require it to be zero.

### M8. `ggml_gallocr_alloc_graph` gained an allocation path for every user

`ggml/src/ggml-alloc.c:1067-1085`: after the realloc check, any buffer that is NULL is allocated "again". Before this commit a NULL buffer here could not occur for a graph that passed `needs_realloc` after a real reserve, so this is dead for the default path, but a reserve that only measured (`ggml_gallocr_reserve_n_size`, `no_alloc`) followed by `alloc_graph` now allocates silently where it used to fail or assert. That is probably intended ("or a reserve that only measured" in the comment) but it changes behaviour for upstream callers; the hooks row exists (`failed to allocate %s buffer again`). Consider restricting the new loop to allocators that were marked by `ggml_gallocr_release_buffers`.

## Notes

### N1. Fidelity could not be checked against Basalt for most claims

The vendored Basalt sources contain `dflash2_vocab.hpp` (used unchanged by the port; the ring and `note_prompt` logic match the claims in the doc, and `draft_cum.hpp`'s DFlash2 table is what `DraftCumTable::Dflash2` uses) and the loan's move rules (`loan_moves.cpp`). They do not contain `serve/verify.cpp` (`kElasticKvBaseBatch`, `kKvGrowCells`), `serve/prompt.cpp` (`plan_lend`), `serve/loans.cpp`, `Dflash2Drafter::kTapRows`, `skip_prompt_gap` or `forget_before`. The figures 4,096/4,096 and 2,048 and the 256-token chunk grid are therefore unverified here; the doc cites them from the owner's reading of Basalt. One difference that is visible in the vendored `draft_cum.hpp`: Basalt scales the base threshold by `draft_cum_scale()` (1.0 to 1.5 by the CPU-served expert bytes per slot, `draft_cum_cpu_mb()`), and the fork still never sets `draft_cumulative_cpu_mb()` (`common/draft-cumulative.h:16` is the only non-test reference), so the DFlash2 rule runs at base 0.35 whatever the pack's placement; the ON line prints `draft_cum_base()`, which shows 0.350. This was already noted in the round K review; it matters more now that the rule is on the DFlash2 column of the job.

### N2. The PLE read-ahead's bookkeeping is consumed by the batch it was not issued for

`src/models/qwen4exp.cpp:2088` (`take_unread`) ends with `pf_rows.clear()`. The server issues `llama_prefetch_prompt` for the next batch while it builds the current batch, before `llama_decode` of the current one; the current batch's `set_input` calls `take_unread`, which clears the rows listed for the next batch. The next batch's `take_unread` then sees an empty list and asks for all its rows again. Correctness is unaffected (the rows are looked up again, the pages are warm) and the benefit that remains is the warm pages, not the skipped second read. If the job shows no gain from `LLAMA_PLE_AHEAD` on the lent path, this is why; keeping the entries whose ticket is newer than the current batch would fix it.

### N3. The loan's state machine

I traced `pp_try` -> `pp_plan` -> `continue` -> `pp_lend` -> `pp_batch_end` -> `pp_pause` -> `pp_return` -> `pp_end` for: two prompt batches then a decode; a prompt batch followed by a tail at or below `n_ubatch`; an alloc failure mid-batch (the `pp_end_r` destructor releases the type's buffers and pauses); a regrow of the lend inside a batch (the lent list is carried in `taken` and re-appended); the elastic cache cutting slots while the loan is paused (`moe_cache_lru::refill` skips slots `< n_retired`, and `elastic_shrink` refuses only while `pp_on`); and `sched_reserve` while paused (`pp_setup` calls `pp_return` first). I found no stale use. The loan's memory is only reused behind the compute stream (`drain()` plus the fence set at the lend), which is the same argument as the layer-major boundary's; I could not check the admitter's event order for the refill from the code alone and it is not CPU-checkable, so the card arms are the evidence.

### N4. `LLAMA_CRASH_TRACE` lives in a static initializer

`src/llama-crash-trace.cpp:121-129` registers the handler from a namespace-scope object. In a shared `llama` library that runs at load; in a static build the linker may drop the translation unit because nothing references it. Referencing a symbol from it (for example a no-op `llama_crash_trace_init()` called from `llama_backend_init`) makes it independent of the link mode.

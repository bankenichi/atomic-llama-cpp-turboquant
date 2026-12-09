# Review: 2026-12 live draft length and streamed-table read-ahead (branch `feat/spec-auto-stream-prefetch`)

This review was written by an AI (Claude Sonnet 5.5, an AI model made by Anthropic) on 2026-12-09. It reviews code written by an AI agent (Claude Opus 5.5). It is committed unedited. The review was read-only: nothing was built or run, no test was executed, and no GPU was used. Runtime statements below are read from the code. Where a statement is an inference about behaviour that was not observed, it is marked "(inference)".

Reviewed: `git diff 611506042..HEAD` (commits 61ad08dfb, 8b45236aa, 4c3195589, 1f14dde30), all 30 changed files. Scope: the draft-length controller (`common/speculative-auto.{h,cpp}`), its server integration (`tools/server/server-context.cpp`), the flags (`common/arg.cpp`, `common/common.h`), the MTP chained-draft cap (`common/speculative.cpp`), the streamed-table read-ahead (`src/llama-tensor-stream.{h,cpp}`, `src/models/qwen4exp.cpp`, `src/llama-context.cpp`, memory-context `get_ubatch_next`), the `include/llama.h` stats struct, the tests, and the docs.

## Verdict

**Approve with should-fix.**

Both features are off or output-neutral by construction. `--spec-draft-auto` is off by default and, when off, the server path is the old path except for one change (S1). The read-ahead only fills a cache that every lookup still consults, so outputs cannot depend on the prediction. I found no blocking defect. The controller has one real failure mode that the tests cannot see: it never learns timings when slots share a batch, and it then probes forever (S2). The doc documents the "time counts only when alone" rule but not this consequence.

The public-repo rule is met: no local path, drive letter, user, machine, host, private project name or job id appears in any added line or in the four commit messages. The commit author is the repository's public noreply identity.

## Blocking

None.

## Should-fix

### S1. With `--spec-draft-auto` off, the MTP chained draft still changes (violates "off changes nothing")

Where: `common/speculative.cpp`, `draft_chain()`, the new `if (dp.n_max > 0) n_draft = std::min(n_draft, dp.n_max);`.

Scenario: auto off, MTP drafter with chain mode on. Near the end of the context or of the token budget, `get_n_draft_max()` returns small values (for example 1 or 2), and the server passes that as `dp.n_max`. Before this change the chain drafted the full `params.n_max` tokens and the generic code after `common_speculative_draft` (the "truncating draft to N tokens" block) cut the result. Now `n_draft` is cut first. With `dp.n_max == 1`, `n_draft < 2` makes `draft_chain` return false and the per-step loop runs instead of the chain. The loop and the chain are different code paths, with different graphs, different draft-context KV writes and different sampler acceptance (`common_sampler_accept` now runs for fewer ids). The first drafted tokens are probably identical, so the output is probably unchanged. The draft-side state and the timing do differ, and the commit text and the round note present this as an auto-only change.

Fix: either keep the old behaviour when auto is off (apply the cap only when the caller marks the cap as the live length, or pass a separate field), or state in the round note that the cap now also applies without auto, with a test near the context end that compares drafts with and without it.

### S2. When window times are never measurable, the controller probes forever and decides from hard-coded priors

Where: `common/speculative-auto.cpp`, `decide()` (first loop, "a neighbour whose verify time was never measured") together with `observe()`, where times enter only when `w.cost_ok`; `tools/server/server-context.cpp`, `spec_auto_record` (`cost_ok = !shared && batch_size == n_verified + 1`).

Scenario: two or more slots generate at once (continuous batching, the normal server load). Every window has `batch_size != n_verified + 1` or `shared == true`, so `cost_ok` is false and `verify` and `draft` never receive a sample. Then:

1. `verify.known(n_cur + 1)` stays false. Each decision enters the probe branch, `set(n_cur + 1, probe)` runs 4 windows at the neighbour, and the next decision returns home for a block of 8 windows. The cycle repeats (1 window in 3 at a neighbouring width, two width changes per 12 windows, so two graph rebuilds). The other neighbour is never probed, because the first loop returns on the first unknown one.
2. All decisions use `verify_ms() == 1.0` for every width and `PRIOR_DRAFT_MS = 1 ms` per step, so the chosen length depends on the constants, not on the machine.

The controller is on a per-slot basis, so one busy neighbour is enough. The doc's "Limits" section mentions that time samples come only from solo steps, but not that this stalls the estimator.

Fix: count windows with and without a usable time. When a neighbour is unknown but the controller has had no cost sample for a long stretch (for example 2 blocks), stop probing and either hold `n_start` or fall back to acceptance-only reasoning with a fixed cost model. Alternatively, accept shared-batch times with a model of the share (tokens in the batch), or rotate the probed neighbour. Add a synthetic test with `cost_ok = false` for all windows (see S4).

### S3. Window time includes the checkpoint-replay decode, attributed to a width the replay did not use

Where: `tools/server/server-context.cpp`, `update_slots` (step start: `if (slot.spec_auto && !slot.spec_is_replay) spec_auto_finish`) and the verify path (`if (!slot.spec_is_replay) spec_auto_record`).

Scenario: a target with full-state checkpoints (`use_ckpt_tgt`, for example hybrid/recurrent models) and a partially accepted draft of width `w`. The window is recorded at its first verify (`n_verified = w - 1`, key `w`). Then `spec_is_replay` is set, the checkpoint is restored, and a second decode (width `accepted + 1`) runs as the next step. That step does not finish the window, so the window's time runs until the step after the replay. `observe` then adds `t_window - t_draft` (verify + restore + replay + checkpoint creation) to `verify[w]`. The estimate for width `w` is therefore the mean over outcomes, which includes a replay with probability `P(partial acceptance)`, so it moves whenever acceptance moves. A change of acceptance can then look like a change of cost and trip the 30 % `COST_JUMP` regime, which marks all other widths as unmeasured and starts new probes (inference). It also biases `T(n)` against wider windows in a way that `E(n)` already accounts for through `r[k]` (inference: some double counting of the cost of rejection).

Fix: either time the first verify alone (end the window at the replay's step start and report the replay as separate overhead), or model the replay explicitly, or document that the time is the full cost of a window including rollback and exclude replayed windows from the cost-regime test.

### S4. Test gaps: the failure modes of the controller that matter on a real server are not exercised

Where: `tests/test-spec-auto.cpp`, `tools/server/tests/unit/test_speculative.py`.

- The simulator always supplies `cost_ok = true` and an exact `t_window_ms`. There is no scenario with `cost_ok = false` (S2), unknown time (`t_window_ms < 0`), outliers (a slow window from queue handling), the `first` and `switched` exclusions, or `on_request()` between requests.
- The simulator's `n_verified` is `min(drafted, n_verify)` and never models the replay (S3).
- The server test `test_draft_auto_keeps_output` checks token equality with a no-draft run and `draft_n > 0`, but not that the controller ran at all: it would pass if `--spec-draft-auto` were silently ignored. A log assertion (the per-request "windows by draft length" line) or a check that more than one length was used would make it a real test of the integration. Its comment says lengths "0 to 8", but the range is `min(auto-max = 6, n-max = 8)`, so 0 to 6.
- `test_draft_auto_off_switch` only checks `draft_n > 0`; it does not show that the length stays at n-max, as its comment says.
- Token equality with the no-draft run at near-ties is the failure the doc itself warns about ("13 of 24 greedy texts differ" on the measured setup). A small model and 9 requests may be stable today, but the test is inherently timing-dependent in what it compares (inference: possible flakiness on a loaded CI machine).
- `test_overhead` asserts `< 20 us` per window over 200 000 windows. In a debug or sanitizer build, or on a loaded runner, that bound can fail without a defect (inference).
- No test starts a request mid-way through a replay or crosses a slot reuse (`done` window of a previous request finishing with `t_window_ms = -1`).

Fix: add the cases above to `test-spec-auto` (they are all model-free) and assert on the server's auto log line in the server test.

## Minor

### M1. Optimism bias towards longer drafts at ties

Where: `speculative-auto.cpp`, `rate_up()`. An up-move is judged with one standard error of the next position's acceptance added (about 0.06 tokens at p near 0.5 with a well-sampled estimate), on an `E(n)` of about 2 to 3. That is 2 to 3 %, above `min_gain` of 1 %. In an exact tie the controller walks up until the marginal acceptance falls by more than the bonus; a down-move uses face value. The loss is bounded (the synthetic tests show at least 98 % of the best fixed rate), but the doc does not name this bias. Consider decaying the bonus as the position's sample count grows past the point where it is measured densely (the code caps `n_eff` at about 65).

### M2. Window time is wall time between step starts, so unrelated server work counts

Where: `server-context.cpp` (`t_step`, `spec_auto_finish`, `t_draft_us`). The window includes queue handling and new-task setup that run before the slot's next step starts, and `t_draft_us` includes `queue_tasks.yield_to_queue`, which can run other tasks. A slot skipped for one iteration (`can_batch_with` false) also stretches its window while `cost_ok` stays true. One such sample shifts an EMA with alpha 0.15 and can trip the 30 % cost-regime test (inference). Consider clamping a sample to a multiple of the current estimate, or using a median of recent samples for the regime test.

### M3. A planned window that never runs is silently replaced

Where: `spec_auto_plan`. If a slot's step is planned (`active`) but its token is not decoded in that iteration (the batch was full, for instance) and the draft was empty, the next step calls `spec_auto_plan` again and overwrites the window; `spec_auto_hist` counts both. The estimators are not affected (the window never reaches `observe`), only the log histogram.

### M4. `--spec-draft-n-min` larger than the effective auto maximum disables drafting silently

Where: `server-context.cpp` slot init (`ap.n_min = min(n_min, ap.n_max)`) against the drafters' own check `result.size() < params.n_min` (for example in the simple, MTP and DFlash paths). With `--spec-draft-n-min 8 --spec-draft-auto` (auto-max 6) the controller asks for at most 6 tokens and the drafter discards every result shorter than 8. Warn at start, or clamp the drafters' n_min too.

### M5. Flag is accepted by the CLI example but has no effect there

Where: `common/arg.cpp`: `set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI})`. Only the server builds a controller. Either drop `LLAMA_EXAMPLE_CLI` or say so in the help text. `--spec-draft-auto-max` is not validated against `--spec-draft-n-max` at parse time (the cap is applied later, silently).

### M6. Drafter-internal adaptation sees the shadow token as a draft

Where: `server-context.cpp`, shadow handling (`draft.resize(n_verify)` after the drafter ran with `n_req`). Drafters that adapt on their own last draft length (for example the n-gram modifier's `n_cur` update from `n_draft_last`) see a draft of `n_req` tokens and an acceptance of at most `n_verify`, which reads as a rejection of the extra token (inference, not traced through every drafter). Auto with such drafters could therefore fight their own adaptation. Consider disabling shadow drafts for drafters that keep such state, or documenting which drafters were exercised.

### M7. `llama_lazy_stream_stats` grew without a size field

Where: `include/llama.h`. The three new fields are appended at the end, which is the least harmful way, but `llama_model_lazy_stream_stats` writes the whole struct (`*stats = res`). A binary built against the old header that passes a smaller struct has its stack overwritten. The fork's header has no versioning convention for this struct. Either add a `struct_size` input, or note the ABI change in the round note and the changelog; the in-tree callers (the test) are fine.

### M8. Read-ahead: prediction work is done even when nothing will be read

Where: `src/llama-context.cpp` (`process_ubatch`) and `src/models/qwen4exp.cpp` (`prefetch_streamed`). For every ubatch that has a successor, the model hashes the next ubatch's n-grams (`get_prev_tokens`, an `unordered_map` of own tokens, and `qwen4exp_ple_rows`) and only then `prefetch_rows` returns early for `LLAMA_LAZY_STREAM_PREFETCH=0`, no cache, or a zero-row request. The cost is small next to a ubatch (inference) but it is paid on the decode thread for nothing. Ask the stream whether read-ahead is on before predicting (a `bool enabled()` accessor). The `dynamic_cast` per ubatch is also avoidable by checking once.

### M9. Read-ahead: a worker exception ends the process, and the fit test ignores hits

Where: `llama_tensor_stream::impl::prefetch_worker` / `prefetch_now`. A `std::bad_alloc` from `pf_buf.resize`, `pf_rows` or the sorts would be uncaught on the worker thread and call `std::terminate`; the on-demand path would have raised the same error on the caller's thread. Wrap `prefetch_now` in a try/catch that logs once and disables read-ahead. Separately, `prefetch_now` skips the work when `misses.size() > cache.capacity`, but not when `hits + misses > capacity`: the hits are promoted first, then inserting the misses can evict the oldest promoted hits, which the next lookup then re-reads (performance only, outputs unaffected).

### M10. Read-ahead statistics and locking details

- `n_prefetch_rows` counts rows read ahead, not rows later used. The header comment says "then found as hits"; that is true on the test fixture (the test shows the sums match) but not guaranteed for a mispredicted ubatch (an image ubatch is skipped, a gap in M-RoPE positions resolves differently from the cell lookup). Reword the comment.
- `llama_tensor_stream::get_stats()` and `cache_rows()` take the stream mutex, which the worker holds for a whole read. A metrics call (for example the server's) can block for the duration of a cold read on a slow drive.
- `t_total_us` now includes the wait for a read ahead in progress (documented), so "time in the stream" can rise while the compute thread is merely overlapped. That is the intended accounting but makes the old number not comparable with earlier logs.

### M11. Read-ahead has no concurrency test

`test-lazy-stream` compares outputs and row counts. Nothing exercises destroying a model with a request pending or a read in flight, a request replacing a pending one, or two contexts sharing a model (all would be natural ThreadSanitizer cases). The code reads correct for these (see below), but it is untested.

### M12. Docs

`docs/development/spec-auto-and-stream-prefetch.md` says the shadow draft "costs one draft step, no verify width". That is true of the verify, but the drafter's draft-context state also processes the extra step, and for chained MTP the chain graph of width `n_req` differs from `n_verify`, so a shadow window can trigger a draft-graph rebuild. Say so in the cost section. The test count "99.3-99.9 %" and "0.07 us per window" are not reproducible from the file; they are measurements I did not run.

## Checked and found correct

Controller and server accounting:

- Plan and window accounting. `plan()` caps `n_verify` by the caller's limit and never requests a shadow past the limit, `n_max` or the permission flag. `observe()` updates `r[k]` for `k <= n_verify` with "accepted >= k", which makes a draft cut short by p-min or by the drafter count as not accepted. The shadow position is updated with a zero when the verified tokens were not all accepted or the draft stopped before it, and with the shadow comparison only when every verified token was accepted. The shadow outcome is `next == shadow` where `next = accepted.back()` is the target's token after the accepted ones, which is exactly the acceptance of the extra position for greedy and sample-and-match verification. It is correctly disabled for rejection sampling of a probabilistic draft and for synthetic acceptance.
- `spec_auto_record` runs at both post-decode paths before any early `return` in the rollback path, and not for the replay pass, so a window is recorded once. The no-draft path records `(0, 0)` and still compares a shadow token. A window with `n_req == 0` has no draft call and records correctly. Empty draft after `n_req > 0` is counted as not accepted.
- Slot reuse. `reset()` clears the histogram and deactivates a planned window; a finished window of the previous request is closed at `DONE_PROMPT` with an unknown time (`task->id` differs), so it reports acceptance only; `on_request()` then makes the next window untimed. `task` being reset at release gives `-1` too. Release in the middle of the accept loop happens after `record`, so the final window is not lost.
- With auto off: `t_step` is 0, `spec_auto` is null so finish/plan/record are no-ops, `n_req == n_draft_max`, `else if (n_req > 0)` is equivalent to the old `else` (since `n_draft_max > 0` there), and the draft-params `n_max` is unchanged. The only behavioural change is S1.
- Multi-slot batches: `shared = drafting.size() > 1` and the `batch_size == n_verified + 1` test keep other slots' work out of the timing; acceptance is per slot and always counted.
- Context-limit caps: the plan is built from `get_n_draft_max()`, so the context room, the remaining-token budget and `--spec-depth-max` still bound every window; a shadow needs `n_cur + 1 <= limit`.
- Estimators: no division by zero or NaN path found. `curve::eval` guards the variance and the no-sample case (`NaN` is mapped to a prior by the callers), `prob_r` and `prob_d` are monotone and clamped, `expected_ms` skips zero-probability terms, `ref_v` is positive when used, `1/n` rates avoid a zero alpha, index ranges are `n_max + 2` and every key is bounded. `ema::add` and `curve::add` average exactly for the first samples. Regime detection resets sample counts to a small number rather than clearing, so relearning is quick and the estimates never become undefined.
- The shadow probability, probe cadence and `epsilon()` decay are bounded and deterministic for a seed. The controller's per-slot seed differs by slot index, so slots do not move in lockstep.
- Buffers: the range is `min(auto-max, n-max)`, so compute buffers and recurrent snapshots sized for `n-max` are never exceeded, and the draft truncation to `n_verify` happens before the checkpoint and `use_ckpt_tgt` decisions, which therefore use the verified length.
- Public flags and docs. Env names, `--no-` variants and the README rows agree with `common/arg.cpp`; default is off.

Read-ahead:

- Outputs cannot depend on the prediction. `read_rows` still looks up every row; a missed or wrong prediction is read on demand; cache contents are the file's bytes either way; duplicates are removed before the read ahead; out-of-range predicted rows are skipped (the on-demand path still asserts).
- Locking. The worker takes the stream mutex for the whole read, `read_rows`, `get_stats` and `cache_rows` take the same mutex, and `misses`, `ops`, `cur_dst`, the bounce buffers and the helper pool are only touched under it, so the pool is never driven by two threads. The request slot (`pf_rows`, `pf_pending`, `pf_quit`) is guarded by its own mutex; lock order is `pf_mutex` released before `mutex` is taken, so no lock cycle exists. A newer request replaces an older pending one. A failed thread start is handled and read-ahead is disabled.
- Shutdown. `~impl` sets `pf_quit`, notifies and joins the worker before stopping the helper pool, so the worker never uses a destroyed pool or file; the worker leaves its loop only between reads. The worker is started lazily, so models without read-ahead have no extra thread.
- Row prediction. `qwen4exp_ple_rows` is the same code as `set_input` (extracted, not copied); the predecessor lookup for the next ubatch takes cells for positions before it and overrides in-ubatch predecessors from the ubatch's own tokens (not yet in the cells), mirroring the order of `get_prev_tokens`; embedding and mixed ubatches and multi-sequence tokens are skipped. A mismatch can only cost a read, not a wrong row. `get_ubatch_next` is correct for both the KV and the hybrid contexts (`i_cur + 1`, `i_next + 1`, status check), and the call sits after `set_inputs` and before compute, with the current ubatch applied.
- Stats. Read-ahead rows, reads, bytes and time are counted separately from on-demand reads; on-demand `n_misses` fall by the same number the read-ahead reads (as the test confirms); `t_total_us` includes the wait.
- `include/llama.h`: the new fields are appended; the in-tree writer zero-initializes then accumulates.

Public-repo rule: all added lines and the four commit messages were searched for drive letters, local paths, user and machine names, hosts, job ids and private project names; none found.

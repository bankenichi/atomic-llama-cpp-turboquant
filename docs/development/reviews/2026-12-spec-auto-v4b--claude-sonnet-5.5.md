This review was written by Claude Sonnet 5.5 as an independent, read-only review of commits 22b3dd57e (round 4 review fixes) and 95da24f9e (DFlash/DFlash2/DSpark draft-window rollover by rebuild) on branch feat/spec-auto-v4 in [local path removed in this public copy], on top of da5a71b1d, dated 2026-12-09. Nothing was built or run; every claim below was checked against the code by reading it.

# Scope and verdict

Follow-up to the first round 4 review (M1, S1-S8). The M1 fix (no catch-up at a request's end, catch up only reused positions at launch, cache entries carry `n_dft`) is sound on the paths I traced: reuse with a larger or smaller `n_past`, cache entry saved while lagging and restored into another slot, context-checkpoint restore, force_spec_rebuild, slot save/restore, context shift, `--spec-draft-auto` off. I found two paths where a stale or wrongly-timed catch-up leaves a request without drafting (S1, S2), one place where an invalidation is undone (S3), and test gaps (S4-S6). The controller changes read correctly; the rebuild of the DFlash window is correct for the retained positions. No must-fix.

# 1. Server draft-context lag

Traced and found correct:

- Draft KV is `[0, spec_lag_from)` at all times while lagging. The skip at `server-context.cpp:5392` sets `spec_lag_from` to the first row's position of a step that has no draft call and no replay. Rejected rows of the previous window are trimmed by the existing `seq_rm` after accept, so the draft holds `[0, pos)`.
- `spec_lag_at_launch(n_past)` (:4855) runs after every `n_past` adjustment (common prefix, `n_tokens_shared`, decision, alora, cache-reuse chunks, force rebuild, `can_reuse_prefix`, checkpoint restore, the `n_past--` rule). `n_past <= lag`: lag cleared, the later `slot.mem.seq_rm(p0, -1)` trims the draft with the target. `n_past > lag`: only `[lag, n_past)` is fed, from the old prompt's tokens, which still equal the new prompt there. No duplicates, no gap.
- Cache entry saved while lagging (:527 `n_dft = spec_lag_from`), restored into any slot (`prompt_load` sets lag from `res.n_dft`, only when `res.restored`): the entry's draft bytes hold exactly `[0, n_dft)`, and the same launch logic applies to whatever `n_past` the new request gets. Entries with `draft_synchronized == false` go through force rebuild (n_past 0).
- Context-checkpoint restore resets `spec_lag_from = -1` (:4818). Checkpoints are only created during prompt processing and are erased when `n_tokens > n_prefix`, so a checkpoint's `n_tokens` never exceeds the lag point; after the restore `n_past <= lag` and the draft rows past `n_past` are trimmed by the common `seq_rm`. Correct.
- Chunk reuse (`n_cache_reuse`) catches up fully before the shift (:4678). Slot save catches up first (:3591); slot restore clears lag (:3665); `prompt_clear` clears it (:573); `copy_state_to` copies it (:1114); context shift catches up first, and the reprefill branch rebuilds both contexts.
- `--spec-draft-auto` off: the skip block is guarded by `params_base.speculative.draft.auto_len` (:5378), so `spec_lag_from` is never set; every catch-up entry point returns at `spec_lag_from < 0`; `prompt_save` passes -1, which `alloc` treats as before; `draft_synchronized` lost the `spec_lag_from < 0` term, which is always true when off. Behaviour unchanged.
- Depth-max bound in `spec_catch_up`: returns without clearing the lag when `n <= spec_lag_from`. The draft is not fed past `depth_max` anyway (:5311), so nothing is missing that was ever fed. Fine.

## Findings

### S1 (should-fix): a lagging slot reused by a child task (n_cmpl > 1) feeds duplicate positions

`copy_prompt_to` (`server-context.cpp:1095`) replaces the child's target and draft rows with the parent's (`mem.seq_rm` then `mem.seq_cp`, both contexts) and clones the prompt, but does not set `other.spec_lag_from` (unlike `copy_state_to`, :1114). Before this commit the stale lag could not exist at that point, because every request ended with a catch-up. Now an idle slot can sit with `spec_lag_from = L >= 0` from its previous request, and a child task takes `get_free_slots` slots as they are (:3394; a child's own `prompt_clear` runs at its release, not at assignment).

Scenario: slot 1 finished a request lagging from L = 120. A parent request with n_cmpl = 2 launches on slot 0; slot 1 gets the child task; the parent finishes the shared prefix (n_tokens_shared = 300) and `copy_prompt_to(slot 1)` copies target and draft rows `[0, 300)`. The child then launches (state STARTED) with `n_past = 300`; `spec_lag_at_launch(300)` sees `300 > 120` and feeds tokens `[120, 300)` at positions `120..299` into a draft sequence that already holds them. The decode fails on the inconsistent positions, `spec_catch_up` takes the failure path: draft sequence removed, `spec_lag_broken = true`, state invalidated, and the child does not draft for its whole request.

Fix: set `other.spec_lag_from = spec_lag_from` in `copy_prompt_to` (the parent is in its prompt phase, so it is -1), or better clear the lag wherever a slot's KV is replaced wholesale at task assignment.

### S2 (should-fix): a media request after a text request that ended lagging is reported as a catch-up failure and loses drafting

At launch `common_speculative_begin_request(spec, id, has_media)` (:4561) runs before `spec_lag_at_launch` (:4855). For draft-simple it sets `media_request[seq] = true` (`speculative.cpp:1184`), after which `can_lag()` is false and `catch_up()` returns false (:1333-1336). Scenario: a text chat turn ends lagging from L; the next turn adds an image, reuses a text prefix `n_past > L`, and `media_supported` is true (so no force rebuild). `spec_catch_up(n_past)` fails: warning "draft context catch-up failed", draft sequence removed, `spec_lag_broken = true`, so `get_n_draft_max()` returns 0 for the whole request, and the context state is invalidated (rebuild on the next request). The draft-simple media path rebuilds its private text projection in `begin()` anyway, so the catch-up was not needed.

Fix: at launch, when the new request has media (or `can_lag` is false), clear the lag without feeding (the media path rebuilds the draft), and do not mark it broken. Alternatively run `spec_lag_at_launch` before `begin_request`.

### S3 (should-fix, low probability): `invalidate()` after a catch-up failure is undone by the next processed view

After a failed catch-up at launch or in the multi-slot view path (`catch_up(sid, pos)` at :5400), the draft sequence is empty, `spec_context_state.invalidate()` is called, but the view (or the prompt batches) is then fed to the draft anyway, and `mark_seq` (:5430) calls `mark_synchronized()` whenever `common_speculative_state_is_coherent` holds, which concerns the implementation's flags, not the sequence content. The slot is then marked synchronized with a draft that has a hole at the front, can be cached as `draft_synchronized`, and restored later; drafts conditioned on an empty prefix are wrong (quality only, the target verifies). Failure paths only happen on a decode error, so this is rare. Suggested: after a failure keep a per-slot "draft broken" flag that `mark_seq` respects until the next full rebuild, or skip feeding views while `spec_lag_broken`.

Related minor (m1): in the draft-call path (:4366) a failed catch-up is not checked before the window drafts anyway; `spec_lag_broken` only stops later windows (`get_n_draft_max`). That window drafts from an empty draft sequence at `pos0`; harmless to correctness, one wasted draft.

# 2. Controller

Read and traced, no logic error found that sticks the slot at width 0 permanently:

- `quit_check` now returns early while `draft_ms(1) < QUIT_DEAR * verify_ms(1)` and clears `zero_cond_from`; once `quit` is set it stays until a move/burst passes, as designed.
- `set_width(move && quit)` resets the back-off only when a quit ends; `on_request` no longer resets the schedule, so `quit_at` runs on the slot's windows. A request that starts at a drafted width clears `quit` (:`on_request`) without resetting the back-off; a re-quit then waits the old back-off. Acceptable, but a slot that quit with back-off 8192 and has a drafted start by `best_measured()` will not test again for 8192 windows after re-quitting.
- `burst_estimate` and the pass test are consistent with how `r[k]` are defined (cumulative acceptance per position). Seeding `r[k].req_v/fast/req_n` and `reset_shift()` is coherent. `set_width(best, ..., best == here)` plus the explicit `quit = false` covers both branches. The failed-burst branch keeps `quit` and doubles the back-off, or retries after 256 windows when a shift fired during the burst.
- Signed `shadow0` samples with the floor at `draft_ms(1)` in `shadow0_cost()`: correct, the `shadow0_has` flag replaces the -1 sentinel properly in all three exits.
- Two-stage width-0 probe: stage 1 now goes home at once when width 0 stays unmeasured and the optimistic reading does not clear `ZERO_GAP`. Stage 2 (after the extension) has no equivalent guard: if the extra windows give no usable times, `w1_measured()` stays false and the stay test runs on the line's value. Rare, bounded.

### m2 (minor): a burst cut off by a request's end is lost and short requests never complete one

`on_request` (:905) abandons a burst in progress (`bursting = false`, width 0) without counting it as passed or failed and without touching `quit_at`. Each new request then starts a fresh burst at its first decision (after `params.block` windows) and needs `SETTLE + probe` more windows. A slot that serves only requests shorter than about `block + SETTLE + probe` windows (a few dozen tokens: tool calls, classifications) never completes a burst, so it stays off, which is the latch this round set out to remove, only for shorter requests. Option: keep `burst_win/burst_acc` across the request boundary, or start the burst at the request's first window when one is due.

### m3 (minor): extrapolation optimism

`burst_estimate` carries the last conditional acceptance `pr[m]/pr[m-1]` to all wider positions. When a width-2 burst accepts every window at both positions, c is near 1 and width 4+ is predicted as good as width 2. A false pass costs a few blocks of drafting before the move tests send the slot back to 0 (back-off reset to 256 on every pass), so a slot with text that drafts a little better than the threshold can cycle at up to ~10 % of windows in a poor regime. Bounded, and the tests show the intended behaviour; consider a mild decay (for example c squared beyond m).

# 3. DFlash rollover rebuild

Verified:

- `plan_make` with `keep_max >= 0`: after the truncation step, `keep = min(keep_max, usable - n_positions)`, `discard = cur.next - min(keep, cur.next)`; when the branch triggers `cur.next > usable - n_positions >= keep`, so `discard > 0` always and `local_begin == keep`. No off-by-one; the unit test values match.
- `apply_window_plan` rebuild: after the truncate step `state.next` equals the plan's `cur.next`, so `keep0 = origin + discard` and `keep` are the plan's. The ring lookup walks down from the newest retained position and stops at the first miss, so `[first, first + have)` is contiguous; `first = keep0 + keep - have`. Local position of row `pos` is `pos - first`, the new origin is `first`, the frontier `origin + next = keep0 + keep` is unchanged, so the following injection at `target_begin` maps to `local_begin = have`. The returned (adjusted) plan is what callers use: `prepare_window` passes the plan by reference, and `verify_local_begin = span_plan.local_begin` (:2719) takes the adjusted value, so `accept()` trims at `local_begin + n_keep` correctly.
- Equivalence with a shift: injection builds each row's K/V from that row's features alone (`dflash.cpp` `build_inject`, no dependence on other cached rows), and a shifted key equals a key computed at the new position (RoPE is additive). So the rebuilt window is equivalent to what a shift leaves for the kept positions, apart from the intended shorter retained history (docs say so).
- Ring: `ring_put` after each successful normal and media injection, host features (not a device chain), so the data is the same that was injected; modulo wrap inside a chunk larger than `rebuild_keep` keeps the newest rows; stale rows only exist at or beyond the frontier and are overwritten by the next injection before they can be read. `ring_clear` in `set_state` is right: a restored window's rows survive in the draft KV but not in the ring, so the first rollover after a restore keeps `have = 0` rows (a full loss rather than a short one), documented as "keeps fewer".
- Verification span: the whole span is reserved first (rebuild happens there), later chunk calls need no rollover (`keep + n_rows <= usable`), accept trims by local positions. DSpark's `sample_from_anchor` reserve, LiliCorr (keyed by target position, not by local) and DFlash2 are unaffected; the LiliCorr `projected` read in `process()` follows the normal injection decode, after the rebuild decodes.
- `draft()` calls `prepare_window(seq, pos0, 0, plan)`: with zero positions no rollover can trigger, so no rebuild inside `draft()`.

### m4 (minor): ring allocation and copy cost

`ring.assign(n_seq, ...)` (:2201) allocates `rebuild_keep * n_embd_enc` floats for every sequence on the first put, zero-filled. With 5 extracted layers of a 8192-wide target and 512 rows that is ~84 MB per sequence (~670 MB for 8 slots), host RAM, only on non-shiftable caches. Allocate lazily per sequence. Also `ring_put` copies every row of every chunk (~160 KB per token at that width), although only the last `rebuild_keep` rows of a chunk can survive; skip the older ones.

### m5 (minor): failure path leaves a gap

`state = { first + off, 0 }` (:2541) after a failed re-injection reports an empty window at origin `first + off`, while the target frontier is `first + have`; the next `prepare_window` then sees `target_begin > absolute_next` and fails for every later injection of that request. Setting the state to `{ frontier, 0 }` (empty window at the frontier) would let drafting recover. In practice `process()` returns false and the server throws, so this is theoretical.

### m6 (minor): knobs

`LAB_SPEC_DRAFT_WINDOW` and `LLAMA_SPEC_DRAFT_WINDOW_REBUILD` are read in the constructor / a static; fine, and the log line says when the rebuild mode is on. `LAB_SPEC_DRAFT_WINDOW` silently also shrinks shiftable windows, which is what the tests want; it is documented.

# 4. Tests

- `tests/test-dspark-legacy.cpp`: tests the plan arithmetic only (keep, discard, origin, local range, span case, no-rollover case) and does what it says. It does not cover truncation combined with a rebuild, `keep_max == 0`, or the apply path.
- S4 (should-fix): nothing exercises `apply_window_plan`'s rebuild branch, the ring, or the verification-span reservation with a rebuild. The docs report a CPU run (Qwen3-4B + DFlash head, window 160), but no test in tests/ or tools/server/tests/ uses `LLAMA_SPEC_DRAFT_WINDOW_REBUILD` or `LAB_SPEC_DRAFT_WINDOW`. A model-backed test that forces the rebuild and checks the log line "rebuilt draft window" and the output tokens against a shift-mode run would guard it.
- S5 (should-fix): the server tests compare greedy output with the target-only output, which holds even when the draft context is wrong (the target verifies). So `test_draft_auto_continued_prompt` and `test_draft_auto_parallel_slots` cannot detect missing or duplicate draft positions. `test_draft_auto_continued_prompt` only asserts `prompt_n < 60`, not that a catch-up of the reused positions occurred nor that no "catch-up failed" warning appeared. Add assertions on the log: a catch-up count > 0 for the continued request and no "draft context catch-up failed" in any of these tests. No test covers a prompt-cache restore of a lagging entry (S1/S2 style paths), n_cmpl > 1, or a media request after a lagging text request.
- `test_draft_auto_ctx_shift`: does test what it claims (it requires the log line "context shift: the draft context caught up first" and equal output).
- `test-spec-auto.cpp`: `test_off_and_back` now covers all three kinds and checks quits (none for cheap shadows, at least one per run for the dear drafter); the limits are loose by design (`BACK_MAX_DEAR = 600` allows the second burst, `BACK_MAX = 200`). `test_quit_across_requests` does test the schedule across requests, but `n_bad = 0` is a dead constant (`r < n_bad` is never true), the `ok` counter is only printed (the per-seed CHECK does the gating), and the requests are 100 windows long, so m2 above is not covered (add a variant with requests of 20-30 windows). The sensitivity sweep and the fixed-rate check (4 % tolerance against measured rates) test what they claim; the fixed-rate check validates the replay's cost model against the numbers it was calibrated on. Thresholds depend on `std::` distributions (the controller's `rng` uses `uniform_real_distribution`), whose output differs between standard libraries, as the `BF16_GATE` comment admits; expect borderline results on another platform or CI.

# Summary by severity

- Must-fix: none.
- Should-fix: S1 (child slot with a stale lag feeds duplicate positions after `copy_prompt_to`); S2 (media request after a lagging text request: catch-up "fails", drafting off for the request); S3 (invalidate undone by `mark_synchronized` after a failed catch-up); S4 (rebuild branch, ring and span reservation untested); S5 (server tests cannot see wrong draft state; add log assertions).
- Minor: m1 (window drafts after a failed catch-up), m2 (burst cut by request end, short requests never test), m3 (extrapolation optimism), m4 (ring memory and copy cost), m5 (failure-path state), m6 (knobs), dead `n_bad` and the unused `ok` in `test_quit_across_requests`, cross-library test sensitivity.

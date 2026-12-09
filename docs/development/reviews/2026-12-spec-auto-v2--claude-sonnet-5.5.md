# Review: 2026-12 --spec-draft-auto round 2 (branch `feat/spec-auto-v2`)

This review was written by an AI (Claude Sonnet 5.5, an AI model made by Anthropic) on 2026-12-09. It reviews code
written by an AI agent (Claude Opus 5.5). It is committed unedited. The review was read-only: nothing was built or run,
no GPU was used. Statements about runtime behaviour are read from the code; where a number is an inference rather than
something read off the code or the round note, it is marked "(inference)".

Reviewed: `git diff b86568ef5..HEAD` on `feat/spec-auto-v2` (commits `c505068ca`, `66b15305b`, `adeef5550`):
`common/speculative-auto.{h,cpp}`, `tests/test-spec-auto.cpp`, `docs/development/spec-auto-and-stream-prefetch.md`,
`docs/development/upstream-convergence-ledger.md`; the server call sites in `tools/server/server-context.cpp`
(unchanged this round) were read for call order.

## Verdict

Approve with should-fix. I found no blocking defect: indices are in range, there is no NaN or division path I could
reach, the slot_view flag is restored on every path, and the `spec_auto_finish` then `on_request` order at DONE_PROMPT
works. The feature stays default off. The should-fix items concern estimator behaviour a long, noisy server session will
meet but the 24-request replay cannot show (rebuild estimate feedback, shift-detector false triggers, start width from
thin evidence, the width-0 return path) and how much the replay gate proves. None of them should hold the merge to the
feature branch; S1 to S3 should be fixed before the GPU run, so that the run measures the intended controller.

The public-repo rule is satisfied: no added line and none of the three commit messages contains a local path, drive
letter, user or machine name, host, private project name or job id (checked by pattern search over the added lines and
the messages). The commit author is the public GitHub noreply identity.

## Blocking

None.

## Should-fix

### S1. One slow window sets the rebuild estimate, and a large estimate suppresses the samples that would correct it

Where: `common/speculative-auto.cpp`, `observe()` (the `rebuilt` branch, about lines 405-410) and `block_len()` (about
line 292).

Scenario: the first rebuild sample uses `a = max(0.2, 1.0 / rebuild_n)` with `rebuild_n == 1`, so `a == 1` and
`rebuild` becomes that single sample outright. A rebuild sample is `max(0, t_v - verify.v[key])`. Unlike time samples it
does not go through `admit()`, so an outlier window (a page fault on a host-RAM-bound model, a queue stall) at the first
changed-width window gives, say, `rebuild = 100 ms`. `block_len()` then returns `MAX_BLOCK` (32) for a 60 ms window.
With 32-window blocks, width changes are rare, so rebuild samples are rare (one per move or probe), and each moves the
estimate only 20 % towards the truth: decaying from 100 ms to 5 ms needs about 15 samples, i.e. hundreds of windows
(inference, from the update rule). While it lasts, moves are charged a rebuild that is too large and reactions are slow.
Separately, clamping each sample at 0 makes the estimate biased upward under noise even when the true rebuild is zero
(inference: of the order of 0.4 sigma of the window time).

Fix: pass rebuild samples through an outlier filter (reject a sample above a few times the current estimate unless it
repeats, as `admit()` does for times), start the average with a robust first value (the minimum or median of the first
few samples), and use a signed mean with the clamp applied to the mean, not to each sample. Add a test that injects one
slow window at the first width change and checks `block_len` and the number of switches afterwards.

### S2. The shift detector can fire on noise in a stationary request

Where: `common/speculative-auto.cpp`, `observe()` (the `SHIFT_MIN` / `SHIFT_DELTA` check, about line 391).

Scenario: stationary acceptance p1 = 0.5 at position 1. The fast average (alpha 1/6) of Bernoulli samples has a standard
deviation of about 0.15; the request mean it is compared with has less. `|fast - req_v| > 0.3` is therefore a roughly
2-sigma event, a few percent of windows at p near 0.5 with a correlation time of about 6 windows (inference: one false
restart per tens to a hundred windows). Every restart sets each position's request estimate to its fast value and
`req_n` to at most 2, so the estimate drops to a noisy value for the next block or two; for positions above the first,
`fast` can be stale (positions not sampled recently). The replay never shows this: its requests are about 60 windows,
stationary, and `n_shifts` is printed only in the off-and-back test, never gated on a stationary stream or in the
replay.

Fix: make the threshold variance-aware (for example `max(0.3, 3 * sqrt(p(1-p) * alpha / (2 - alpha)))`, or require the
condition on two consecutive windows), restart higher positions only from positions that were sampled in the last few
windows, print `n_shifts` in every replay case, and add a gate: a stationary p = 0.5 stream of 5,000 windows triggers at
most a handful of shifts.

### S3. `best_measured()` picks a request's start width from one sample

Where: `common/speculative-auto.cpp`, `best_measured()` (about lines 308-328) with `prob_r` / `prob_d` under `slot_view`.

Scenario: under `slot_view` the prior is bypassed whenever `r[k].slot.n > 0`, and `slot.v` is the exact mean of the
first samples (alpha is `max(0.03, 1/n)`). A width probed once (4 windows, 3 time samples; `verify.known` needs a single
sample) with two lucky acceptances at position 3 gives `r[3].slot.v = 1.0` and a very high `rate(3)`. The next request
then starts at 3, rebuilding and drafting long until the first block ends. A second bias: `r[k]` is sampled only in
windows planned at width >= k, i.e. when the controller chose a long width, which is when the text was favourable.
(`accepted` only demands `slot.n > 0`.)

Fix: require a minimum slot evidence (for example `slot.n >= 8` for every position up to n) or blend with the prior at
low n (`value()` with the slot weight capped), and fall back to the current width otherwise. Test: a slot whose only
measurement of width 3 is a handful of lucky windows must start the next request at its established best width.

### S4. At width 0 the shadow budget cap overrides the "quarter of the windows" floor

Where: `common/speculative-auto.cpp`, `plan()` (about lines 206-216); doc claim in the round note ("at width 0 a quarter
of the windows").

Scenario: `p = min(max(want, floor), cap)` with `cap = 0.01 * expected_ms(0) / step`, where `step = draft_ms(1) -
draft_ms(0)`. With the round note's student costs (verify 9.12 ms at width 1, draft 1.21 ms for one step) `cap` is
about 0.075, so a shadow draft comes every ~13 windows, not every 4; where a draft step is a larger share of a width-0
window (a separate draft model on a dense target) it is rarer still. Shadow samples at width 0 are the only information
for r[1] (no verified positions), and the shift detector needs 8 of them (`SHIFT_MIN`), so drafting can take more than
100 windows to resume within a request on such a setup (inference). `test_off_and_back` uses the cheap-draft host-bound
scenario (`cap` about 0.26 there, so the quarter floor is nearly met), which hides this.

Fix: at width 0 let the cap be a larger share (a few percent of the window time), or document the effective rate and
state that the return time scales with it; add the off-and-back test on the student cost set.

### S5. The replay is a fair comparison but a narrow gate; the 0.75 to 0.60 share change is not justified

Where: `tests/test-spec-auto.cpp`, `test_replay()` and its helpers; `main()`, the "flat, 4 better by 2 %" line.

What is fair (checked): every policy, fixed, oracle and auto, runs through the same `replay()` with the same costs, the
same rebuild charge (every changed width, the first window of every request) and the same jitter model; each policy
meets an rng stream seeded by (seed, request), so draws are not paired but are unbiased; and the best fixed length is
the maximum over six or seven noisy policies, which biases it upward and so is conservative against auto. The oracle
ignores rebuild costs and is only a reference.

What limits it:
- Requests are at most 128 tokens (about 60 windows) and acceptance is stationary within a request, so neither the
  shift detector (S2) nor the request estimate's saturation (24-window memory) is exercised, whereas server requests run
  to thousands of tokens.
- The rebuild costs gated on (5 ms and 1 ms) are assumptions; the round note says they are to be measured on the GPU.
  The ungated 20 ms case passes at 98.6 % against a 98.5 % gate, and the second-half gates (98.3 % and 98.2 % against
  98.0 %, per the round note) have margins of 0.2 to 0.3 points.
- The profiles and the costs are fitted from the same 24 prompts the controller's constants were tuned on (inference
  from the round note and commit messages); there is no held-out set, so the gate measures fit to those requests as much
  as generalisation.
- The replay observes the last window of a request with a real time, whereas the server finishes it at the next
  request's DONE_PROMPT with `t_window_ms = -1`; the replay has no `cost_ok == false` windows and no outliers.

The loosened share check: `test_converges(f4, ..., 0.60, ...)` was 0.75. The remaining checks (choice ratio 0.985 and
the trace rate) still bound the rate loss, and a 2 % near-tie costs at most 2 % when mis-chosen, so the loosening does
not hide a rate regression in that scenario. But the round note's reason ("the request estimate is noisier in stationary
single streams") describes a real behaviour change: with `W_REQ = 24` and the slot weight capped at 4, a long
stationary request's per-position estimates carry a standard error around 0.07 at p = 0.5, above the 1 % `min_gain`,
so near-ties churn and each churn pays a rebuild (inference). The number to justify 0.60 (the share actually achieved)
is not reported.

Fix: print the achieved share and switches per 1,000 windows for the stationary scenarios and set the threshold a margin
below the observed value, with a sentence in the test; add a replay case of long requests (1,000 or more tokens,
stationary) gated on rate and on switches per window; consider letting the slot weight grow while no shift is seen.

## Minor

### M1. The stale-probe rule overrides "a longer neighbour is not probed once two widths are measured"

Where: `common/speculative-auto.cpp`, `decide()` (about lines 480-523).

Scenario: after an up-move to `target`, its upper neighbour has `verify.at == min/2`, so `windows - at > stale` holds and
it is picked as the probe (`pick = target + 1`), two widths above the width the slot was running a decision earlier.
The skip for `nb == n_cur + 1` applies only to the first (unmeasured) loop, so the doc and header comments are right
only for the first loop. Cost: four windows and two rebuilds at a possibly bad width each time the frontier advances.
Fix: skip unmeasured longer neighbours in the stale loop too, or state in the comments that the frontier is probed.

### M2. `rate()` and friends are cubic in n_max

Where: `common/speculative-auto.cpp`, `prob_r` / `prob_d` / `expected_tokens` / `expected_ms`.

`prob_r(k)` recurses and calls `prob_d(k)`, which also recurses, so `expected_tokens(n)` is O(n^3), `rate()` is O(n^3),
`plan()` evaluates two or three rates per window and `decide()` O(n) of them. At `n_max` 6 this is the 0.7 us the round
note quotes; at 16 or more (large block drafters) it is not. `test_overhead` also feeds windows recorded from another
controller's plans, so it times a mismatched trace. Fix: compute `r` and `d` prefix arrays once per call.

### M3. Windows from shared batches update `prev_key` but are not rebuild-aware

Where: `observe()`, `prev_key = key` before the `cost_ok` test.

A window whose batch included another slot has a different graph shape, so the next solo window rebuilds, but its key
equals `prev_key` and it is taken as a clean time sample (inflating `verify.v` a little; `admit()` only rejects above
1.3x). Fix: set a "shape unknown" state (`prev_key = -1` with the following window treated as rebuilt) when `cost_ok` is
false.

### M4. A slot that never runs alone can hold at width 0 for the length of the load

Where: `decide()` hold rule; `on_request()`.

`best_measured()` needs time samples, so under permanent sharing a slot that reached 0 before the load keeps 0 (the hold
rule keeps `n_cur`, shadow drafts update acceptance only and nothing acts on them). The doc states this for the cold
start (1) but not for 0. Fix: document it, or let acceptance alone raise the width from 0 when times are stale.

### M5. `test_off_and_back` does not assert the width at the recovery boundary

`back_at` is the first window at or after 400 with `width() >= 1`; if the controller had already left 0 during the bad
phase, `back_at` is 1 and the check passes vacuously. Assert `ctl.width() == 0` at window 399. The 16 and 48 window
limits sit well above the 12 and 12 the round note reports, which is reasonable.

### M6. A request ending inside a probe

`spec_auto_finish` (last window, untimed) runs `observe`, which can start a probe via `decide()`; `on_request` then
clears `probing` and drops `n_home`. If nothing is measured (`best_measured() < 0`) the slot stays at the probe width;
`switches` also counts the `on_request` re-width. Rare and harmless in effect; set `n_cur = n_home` when a probe is
cancelled.

### M7. Early stops turn many windows into rebuild samples

With `--spec-draft-p-min` the verify width varies per window; every window whose width differs from the previous one is
treated as a rebuild sample and not as a time sample, and `last_cost_at` is not refreshed by it. If widths change
almost every window the hold rule (32 windows without a usable time) can trigger. Not observed in the tests (the
p-min scenario passes), but worth a test with a high stop rate.

### M8. Thin test margins

The second-half gates (98.0 %) and the 20 ms sensitivity case (98.6 % against 98.5 %, not gated) leave 0.2 to 0.6
points. The tests are deterministic (fixed seeds), so they are not flaky, but any later controller change will move
them by more than the margin; print the margin in the CHECK message so a regression is visible before it fails.

## Checked and found correct

- Index ranges: `r` and `d` have `n_max + 2` entries; `r[w.n_req]` is reached only for `n_req < r.size()` and
  `n_req <= n_max + 1`; `verify.at[nb + 1]` and `verify.known(nb + 1)` use `nb <= n_max`; `rate_up()` is guarded by
  `n_cur < n_max` in `plan()` and `in_range` in `decide()`; `prob_d(k)` returns `prev` past the end.
- Division and NaN: `block_len` clamps the time to 1e-3, `rate_over_block` has a positive denominator, `rate_up` bounds
  the variance below by 0.01 and `n_eff` by 1, `verify_ms` and `draft_ms` replace NaN, `admit()` is entered with
  `n[key] >= 3`.
- `slot_view` is set and cleared inside `best_measured()` only, which is not re-entered and has no early return;
  `rate()` is const and the flag is mutable for that reason.
- Call order: `spec_auto_finish` (acceptance only, `t_window_ms = -1` because the task changed) then `on_request()`
  works: the untimed window still updates acceptance, `first` and `switched` are reset, and `warm` is set at the first
  `on_request`, so a cold slot keeps width 1 and the second request is the first to use `best_measured()`.
- `prev_key = -1` and `first = true` at `on_request` keep the first window of a request out of both time and rebuild
  samples; `switched` and a key change are both counted as rebuilds, and a width capped by the token budget is a
  rebuild sample, not a time sample.
- The shift detector at width 0 sees only shadow samples in `r[1]`; once `req_n` is back at 2 after a restart it cannot
  re-trigger until 8 further samples, so it cannot loop; at width 0 with shadows disabled, stale probes (256 windows)
  and the random probe still return to width 1, so a stuck 0 is bounded.
- `rate_over_block` for an up-move multiplies `rate_up()` by the target's time, so the bonus enters the expected tokens
  once; the stay option carries no rebuild charge, as it should; the block after a move is `block_len(target)`, the same
  length the move was priced over.
- Probe logic: with fewer than two measured widths an upward neighbour is probed first and then the lower one (a cold
  slot measures 2 and 0 before it decides), and `n_known` counts keys with at least one sample, consistent with
  `verify.known`.
- The hold rule without usable times keeps the cold width 1 (test updated accordingly) and `last_cost_at` starts far in
  the past so the first decisions hold until a sample exists.
- Shadow budget: `cap` is the share of window time as documented; `near` gates the frequent regime on the next length
  being within 5 % of the current rate.
- Replay arithmetic: array bounds (`p[6]`, `verify[8]`, `draft[8]`) hold for caps up to 6 (`p[n_verify]` with
  `n_verify <= 5`, `draft[n_req]` with `n_req <= 7`); requests with one token produce no windows and only call
  `on_request`; the numbers in the round note's table correspond to the gated and ungated cases in `test_replay()`
  (labels, caps, rebuild values and seeds match), though I could not recompute the throughputs without running it.
- Documentation matches the code on block length (4), probe probability (15 % decaying to 1 %), stale window (256), up
  bonus, rebuild share (3 %, at most 32 windows) and shift parameters, except the width-0 shadow rate (S4).

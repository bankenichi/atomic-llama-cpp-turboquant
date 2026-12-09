# Live draft length and reading a streamed table ahead (2026-12)

Written by an AI agent (Claude Opus 5.5) on `feat/spec-auto-stream-prefetch` from `main` `611506042`; the controller
was reworked after its first GPU measurement on `feat/spec-auto-v2` from `b86568ef5` (section 1, "Round 2"), and its
cost and decision layers again after the second on `feat/spec-auto-v3` from `5390ab87e` ("Round 3"). Two speed
features: the server picks the draft length of every verify window from measurements (`--spec-draft-auto`), and a
streamed n-gram table (`--lazy-mode stream`) reads a prompt's next ubatch's rows while the current ubatch computes.

## 1. Live draft length (`--spec-draft-auto`)

### Why

The best draft length depends on the machine and the placement, not on the model alone. Two measurements on one 16 GB
card with Qwen3.8-Flash-Next and the same small MTP draft head, greedy, 24 prompts x 128 tokens:

| placement | no draft | n_max 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3-bit model, experts of 42 of 48 blocks in host RAM (tok/s) | 25.8 | **29.6** | 28.7 | 25.8 | 22.2 | 20.6 | |
| a smaller student, everything on the card (tok/s) | 110 | 123 | 138 | 152 | **164** | 150-153 | 154 |

With the experts in host RAM every verified token reads its experts from RAM, so a window's time grows with its width:
a fit gives T(n) = n x 1.6 ms (draft steps) + 20 ms + (n + 1) x 19 ms, and one draft token is best. With everything on
the card the verify time is nearly flat beyond one token and four draft tokens are best. A fixed `--spec-draft-n-max`
is right for one of the two at most, and the right value also moves with the text (acceptance), the context depth
and the device's other load.

### What it does

One controller per server slot (`common/speculative-auto.{h,cpp}`; the slot reports every window, the controller
holds no model). It keeps running estimates of

- `r[k]`: the probability that a window accepts at least k draft tokens when it may draft k or more (cumulative
  acceptance per position). A draft that `--spec-draft-p-min` cut short counts as not accepted at the positions it
  did not reach, so the confidence stop is part of the estimate;
- `d[k]`: how often the drafter produces a k-th token at all (the p-min stops);
- the wall time of a window per verify width (draft tokens + 1), without the draft call, and the time of a draft call
  per number of draft steps, from settled windows only, pooled across widths (round 3, below),

and picks the length n that maximizes E(n)/T(n): E(n) = 1 + sum of r[k] for k <= n; T(n) = the expected draft time of
the steps that run plus the expected verify time, over the distribution of the drafted length that d[] gives (a draft
that stops early ran one step more than it produced).

- **Acceptance follows the request, times the hardware.** Each acceptance estimate blends a conservative prior (the
  first position 0.5, each next one 0.6 of the one before; worth 2 windows), the slot's long-run estimate (a slow
  moving average over all its requests; worth at most 4 windows) and the current request's own (the mean of its first
  48 samples, then a moving average over ~48; worth at most 48). A request starts from the slot's history and is
  judged on its own text after a few windows. Within a request, a jump of the first position's acceptance restarts
  the request's estimates and brings the next decision forward: two one-sided CUSUM tests (sums of the log-likelihood
  ratio of p0 -/+ 0.35 against p0, the request's estimate, while positive; threshold 7) see a fall from 0.8 to 0.2
  after ~10 samples and raise a false alarm about once per 3,000-4,000 samples of a stationary text at p = 0.5 (the
  noisiest case). The first position restarts from the samples since its test last stood at 0 (the change point's
  estimate), other positions sampled in the last 6 windows from their recent average, the rest from the slot's
  history. Slower drifts are followed by the moving average. Times stay the slot's.
- **Where a request starts.** A cold slot starts at width 1. Every request starts at the best width on the slot's
  long-run estimates (a moving average over ~200 windows, so one low-acceptance request does not set the next start),
  among the widths measured well: every position up to it seen 8 times or more in the slot, its time measured itself
  or predicted by the pooled line through two measured widths. Width 0 only when the slot ended its last request there
  and 0 is 5 % ahead of every other width. That costs nothing: the request's first window rebuilds the verify graph
  anyway, since the prompt's last ubatch had another shape.
- **Costs (round 3).** A window's time is a sample only once settled: the first 3 windows after any change of the
  verify width (a request's start, a move, a draft capped by the token budget or stopped early, a window after a shared
  batch) are slower on a GPU (the graph rebuild, then warm-up) and measure the switch penalty instead, against the
  width's own settled time. Each width's time is a robust running value: the median of its first samples (the smaller
  of two), then clipped (Huber) steps over ~66 samples; a sample more than 30 % away is left out unless 5 come in a row
  on the same side (then the cost changed and the width restarts from them). Across widths the times are pooled: a
  monotone line, verify = a + b w over widths >= 2 and draft = c0 + c1 s, weighted by each width's samples, is the
  prior, and each width's own samples pull its time away from it (weight n : 8). A width used rarely is judged on the
  line (all windows of all widths), one used a lot on its own windows: on a device the verify time need not grow with
  the width (kernels change with the batch), and a strict line mispriced the student's best width (round 3). Width 1
  (no draft) keeps its own value once it has 8 settled windows; before that the line's value stands in, which on a
  device is the higher one. The uncertainty of each predicted time counts its own samples, the line's level and slope
  errors and its misfit (how far the measured widths sit from it beyond their noise), propagated through the blend. A
  width not measured lately may sit at an old cost level (costs drift: a longer context, clocks, other load): its
  samples' weight halves every 512 windows, so the line's level comes from the widths measured lately, and after 2,048
  windows without a sample it starts afresh. A drafter that stops early varies the verify width from window to window,
  and a window at another shape pays a rebuild: the expected time of a length adds the switch penalty times the chance
  that two successive windows differ.
- **Moves (round 3).** Every block of 4 windows (2 in the cold phase: a slot's first request and the 64 windows after a
  cost regime change), the width may drop to any shorter length or grow by one when the predicted gain beats the
  uncertainty of that gain (the delta method on the log rates: its cost part and half its acceptance part) plus the
  switch penalty spread over 48 windows plus 1 %; a move straight back to the width this request just left pays its
  penalty twice. Width 0 needs clear evidence: 16 samples of the first position in the request and two standard errors;
  leaving it needs half of one. The up-move is judged with half a standard error of the next position's acceptance added
  (see the shadow drafts). The switch penalty is measured (above) and starts robustly (the first sample counts for at
  most a quarter of the settling windows' time, then the smaller of two, then the median of three, then a signed moving
  average without outliers). llama keeps one graph per context; the CUDA backend keeps one CUDA graph per shape.
- **Shadow drafts.** Now and then the drafter is asked for one token more than is verified. When every verified token is
  accepted, the target's next token shows whether the extra one would have been: a sample of the next position's
  acceptance for one draft step, no verify width. Frequent (2 / (2 + evidence)) while that position has little evidence
  and the next length is within 5 % of the current one, on the request's estimates and on the slot's long-run ones (only
  then can its acceptance change the choice), else 5 % of the windows; never more than 0.5 % of the window time (3 % in
  the cold phase). At width 0 as many as 3 % of the time allows, at most 40 % of the windows (a draft step is ~13 % of a
  width-0 window on the card, ~4 % with the experts in host RAM, so ~30 % and 40 %): they are how drafting comes back,
  and they cost that share for as long as the text stays hopeless. Exact for greedy and sample-and-match verification
  (the target's token at that position is the one it samples anyway); off for rejection sampling of a probabilistic
  draft, for synthetic acceptance, and with n-gram drafters (they adapt their own length to how much of their last draft
  was accepted, and would read the unverified shadow token as rejected). Because the next position is seen sparsely
  until the length moves there and densely after, its estimate reads low on average (by about half a standard error in
  the synthetic tests); the up-move is judged with half a standard error added, which at an exact tie leans towards the
  longer length.
- **Probes (round 3).** While fewer than two widths >= 2 are measured, a neighbour is measured first. A probe runs 8
  windows (3 settling + 5 settled); if the probed width then passes the test a move from home to it would face (its gain
  beyond z standard errors and 1 %), it stays (the probe was the move). A width whose point estimate wins but whose test
  fails for want of its own samples (fewer than 5) is probed, at most once per 48 windows. A neighbour of the chosen
  width that is near (within 5 %) and not measured for 1,024 windows is probed again, as is one whose time rests on
  fewer than 5 samples of its own (it may only look far); otherwise a probe happens with a probability that starts at 15
  % per decision and decays to 1 %. Width 0 with its time unmeasured is probed when the request's acceptance has been
  low for 16 samples and 0 would win at the optimistic end of its estimate. A probe cut short by the request's end
  returns to its width.
- **Regime changes.** When the current width's time restarts (5 samples in a row more than 30 % away), every other
  width's time, the draft times and the switch penalty are measured afresh, the cold phase starts again, and the probe
  probability rises again.
- **Range.** From `--spec-draft-n-min` (0 by default: the controller may stop drafting when it does not pay) to
  min(`--spec-draft-auto-max` (6), `--spec-draft-n-max`). It never drafts more than `--spec-draft-n-max`, so the
  compute buffers and the recurrent state snapshots stay sized as configured; set `--spec-draft-n-max` to the widest
  window worth considering. The slot's context room and token budget cap each window as before.
- **Timing.** A window runs from the slot's step start to its next step's start, so its time covers the draft, the
  verify and the server's own work around them. Its time counts only when the batch held this slot's tokens alone (no
  other slot, no prompt) and the window needed no checkpoint replay (a target that rolls back by restoring a checkpoint
  and decoding the accepted part again; recurrent targets whose snapshots cover the draft, such as Flash-Next, never
  do); acceptance always counts. Outliers and settling windows: see the costs above. Without a usable time (a settled or
  a settling window) for 48 windows (the slot shares every batch with other slots or prompts), no probes are made (they
  would measure nothing); the width still moves on the acceptance the windows keep measuring, among the widths whose
  times are known (a slot at width 0 resumes drafting this way), and holds when none are.
- **Drafters.** Any: the length reaches the drafter as the per-draft cap that already limits drafts to the context
  room (`common_speculative_draft_params::n_max`). The MTP chained draft, which otherwise runs `n_max` steps and has
  its result truncated, stops at the cap when it is the live length (`n_max_live`); without `--spec-draft-auto` it
  is unchanged.
- **Where.** In the server and in `llama-cli`, which runs the server's slots in process.

### Default: off

`--spec-draft-auto` is off by default (`--no-spec-draft-auto` states it explicitly), for two reasons:

1. With it the draft length depends on timing, and the verify batch's numerics differ slightly from single-token
   decode, so greedy texts can differ between runs at near-ties (with any fixed length, 13 of 24 greedy texts of the
   host-RAM model differed from the no-draft run, with every head alike; repeats of one setting matched). Users who
   need bit-stable greedy output across runs keep it off.
2. Its first two GPU measurements missed the target (rounds 2 and 3 below); round 3's controller has not yet been
   measured on a GPU. The plan is to turn it on by default once it comes within about 1.5 % of the best fixed length
   on both placements on the GPU.

### Round 2: the first GPU measurement and the rework

On the host-RAM model above with the 0.5-bit head (24 prompts x 128 tokens, token-weighted decode rate: all tokens
over all decode time), the first controller reached 28.41 and 27.61 tok/s in two runs against 29.14 for the best
fixed length (n_max 1): 97.5 % and 94.8 %. Its per-request lines showed two losses:

- **Start.** With no samples, positions past the first were extrapolated from the first windows (all accepted), so a
  cold slot started at width 2-3 and reached width 1 only after ~180 windows (12-15 s of decoding).
- **Lag.** Acceptance estimates kept for the slot over all its requests (a ~30-window average, one move per 8
  windows) followed each request's text late: in some requests width 2 where 1 was best (25.8-26.6 against 29.4
  tok/s), drafting turned off after a low-acceptance request had passed, and still on in the request where no draft
  (25.7) beat every draft length (auto 21.5 / 20.6). Per-request adaptation did win some requests: it has value, it
  was too slow.

Measured there: verify time by width 1-5 ~38.6 / 61.0 / 76.7 / 103.2 / 121 ms, draft call by steps 1-4 ~1.3 / 2.6 /
3.6 / 9.9 ms. The rework is what this section now describes: per-request acceptance blended with the slot's history,
a shift test within a request, a cold start at 1, every request starting at the slot's best well-measured width,
moves every 4 windows (longer where a rebuild is dear) with the measured rebuild cost paid, cheaper shadow drafts.

**The replay** (`test-spec-auto`, CPU). 24 held-out prompts back to back on one slot; per-request acceptance fitted
from fixed-n_max runs of the same prompts (cumulative acceptance per request at n_max 1-5 or 1-6, differenced);
window costs fitted so that every fixed length's expected rate equals the measured token-weighted rate; a graph
rebuild charged to every change of verify width; 32 seeds (16 at first: between controller variants of equal merit
the rates moved by +-0.3 points, the size of the second halves' margin); token-weighted tok/s:

| setup (rebuild) | no draft | n1 | n2 | n3 | n4 | n5 | n6 | per-request oracle | round 2, first | **round 2, after review** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| host-RAM model, cap 4 (5 ms) | 26.20 | **29.02** | 27.79 | 24.91 | 21.01 | | | 29.68 | 28.96 (99.8 %) | **28.94 (99.7 %)** |
| all on the card, cap 6 (1 ms) | 109.55 | 129.15 | 142.28 | 157.79 | **164.85** | 154.40 | 149.09 | 169.13 | 163.58 (99.2 %) | **163.22 (99.0 %)** |
| host-RAM -> card on one slot, second half (cap 6) | | | | | | | | | 98.6 % | **98.6 %** |
| card -> host-RAM on one slot, second half (cap 6) | | | | | | | | | 98.3 % | **99.2 %** |
| host-RAM model, requests 10x longer (cap 4, 5 ms) | 26.23 | **29.02** | 27.84 | 24.84 | 20.85 | | | 29.73 | 101.2 % | **101.3 %** |
| all on the card, requests 10x longer (cap 6, 1 ms) | 109.63 | 128.95 | 142.40 | 158.05 | **164.97** | 154.26 | 148.28 | 170.03 | 101.2 % | **101.2 %** |

Gate: >= 98.5 % of the best fixed length on both setups (>= 98 % for the second halves; the long requests also at
most 30 width changes per 1,000 windows: 19-21 measured): passed. "Round 2, first" is the controller before its
review, run on the same tests. The first controller (round 1) scored 98.9 / 97.3 / 95.9 / 98.1 % in the 16-seed
version of this replay; the replay is kinder than the GPU was to it (98.9 % here, 97.5 / 94.8 % there), so the GPU
runs decide. Over 100 % on the long requests: each request's best length differs, and the controller follows them.
Rebuild-cost sensitivity (not gated, the rebuild is measured on the GPU): host-RAM model 0 / 20 ms 99.8 / 99.1 %, cap
6 99.8 %; card 0 / 4 ms 99.3 / 98.1 %. About 1.3-2.0 width changes per request; the controller's measured rebuild
matched the simulated one (e.g. 4.0 of 4.0 ms).

**Review.** An independent review of this round (Claude Sonnet 5.5, read-only,
[`reviews/2026-12-spec-auto-v2--claude-sonnet-5.5.md`](reviews/2026-12-spec-auto-v2--claude-sonnet-5.5.md),
committed unedited) approved with should-fix items; outcomes:

| Item | Outcome |
|---|---|
| S1 one slow window set the rebuild estimate, and a large estimate starved the samples that would correct it | Fixed: robust start (first sample at most a quarter of the window time, then the smaller of two, then the median of three), signed mean clamped at use, outlier filter (1.3x, three in a row count), measured afresh after a cost regime change. Test: one slow window at the first rebuild sample, 8 seeds: 0.5 ms after 300 windows (the controller before: 13.3 ms) and 94 switches against 104 clean (before: 80) |
| S2 the shift detector fired on noise | Replaced by two one-sided CUSUM tests (threshold 7). Test: stationary p = 0.5 at every position, 4 x 5,000 windows, at most 5 shifts each: 0 / 2 / 0 / 4. In the convergence runs 0-2 shifts per 6,000 windows (before: 4-9). Positions not sampled in the last 6 windows restart from the slot's history, not from a stale average. A shift now brings the next decision forward |
| S3 a request's start width chosen on one sample | Fixed: every position up to the width seen 8 times or more in the slot, its time 3 times or more. Test: cold slots whose first request is lucky (everything accepted) and ends after 12-80 windows: 0 next requests start at a poorly measured width (before: 42 of 69) |
| S4 at width 0 the time cap overrode the quarter of windows | Width 0 gets its own cap, 5 % of the time (a quarter of the windows on both test cost sets). Off-and-back test now on flat (card-like) costs too, 16 seeds: drafting resumes after a median 40, at most 76 windows (before: 72 / 168) |
| S5 the replay a narrow gate; the 0.75 -> 0.60 share change unjustified | Replay at 32 seeds; long stationary requests (10x) gated on rate and width changes per 1,000 windows; margins printed. The request memory grew from 24 to 48 samples (jumps are the shift test's): the 2 % near tie now holds 0.95 of the windows at the better length (before: 0.75; threshold back up to 0.85) |
| M1 the stale-probe rule probes the unmeasured frontier | Kept and documented: removing it starved the card-like setup's climb (the line through narrow widths extrapolates the flat verify times badly; the student replay fell to 97.6 %) |
| M2 the estimates cubic in n_max; the overhead test timed a mismatched trace | One pass per estimate (prefix arrays, recomputed when the estimates change); the test times a live loop: 0.27 us per window at n_max 6, 0.55 at 16 (before: 0.74 / 7.8) |
| M3 a window after a shared batch taken as a clean time | Fixed: it is a rebuild sample |
| M4 a slot that never runs alone holds width 0 | Fixed: without usable times, moves among widths with known times (no probes) |
| M5 the off-and-back test passed vacuously if 0 was left early | Asserts width 0 at the last bad window; 16 seeds with median and maximum limits |
| M6 a request ending inside a probe | Fixed: back to the probe's home width |
| M7 early stops turn windows into rebuild samples and starve the hold rule | Fixed: rebuild samples count as usable times. Test: flat costs with frequent p-min stops (the width changes nearly every window): 99.7 % of the best |
| M8 thin margins | Margins printed with every gated replay line and test |

### Round 3: costs as a GPU delivers them

Round 2's controller measured on the GPU (24 prompts x 128 tokens, token-weighted decode):

| setup | best fixed | auto, two runs |
|---|---|---|
| host-RAM model, 0.5 head | n1 29.06 / 29.09 | 27.96 (96.2 %), 28.59 (98.3 %) |
| all on the card, 0.5 head | n4 166.5 (n2 142.1, n3 157.8, n5 156.3) | 152.1 (91.4 %), 152.8 (91.8 %) |
| all on the card, 0.67 head | n4 167.87 (n3 157.68) | 155.12 (92.4 %) |

On the card both runs sat at width 3 for nearly every request: its time estimates came from sparse windows right
after a width change, which are slower (the graph rebuild of up to ~10 ms, warm-up) and noisy (+-10 %), and on nearly
flat device costs that noise decided between widths (its final line: verify 13.6 13.3 13.5 11.9 13.3 ms by width,
width 4's predicted rate 142 tok/s against the 166.5 that fixed n4 delivers). On the host-RAM model one run spent 333
windows at width 0, and a width-0 window with the draft head loaded cost 40-45 ms there against 38.1 without a head.
The replay passed round 2 because its costs were exact.

**The replay now models that.** `gpu_like` costs: +-10 % noise per window, 3 % of the windows x1.5-4 and 3 % of the
draft calls x2-8 (outliers), 10 ms more on the first window after a change of verify width and a quarter of the
previous extra on each next one (warm-up; the measured part is the first window), +6 % on a window without a draft
while a head is loaded (the lower of the two measured values). Round 2 fails it, as on the GPU: 93.8 % of n4 on the
card (GPU 91.4 / 91.8 %), 92.9 % in the second half of host-RAM -> card; the host-RAM model passes at 98.7 % (GPU
96.2 / 98.3 %), so the replay stays kinder there.

**The rework** is the costs, moves and probes described above: settled windows only, a robust value per width,
monotone pooled lines as the prior with each width shrunk to its own samples, moves that must beat their uncertainty
and the switch penalty, width 0 on clear evidence, probes past warm-up that keep a winning width, a quick cold phase.
One deviation from the brief (a strictly monotone line fitted to all windows): the costs that reproduce the card's
measured fixed-length rates are not monotone in the width (verify 9.1 12.5 13.4 12.6 11.9 12.5 12.5 ms for widths
1-7; round 2's own settled estimate for width 4, 11.9 ms, sits below its neighbours too), and a monotone line
flattened exactly the dip that makes n4 the best length (the card's replay at 96-97 % on clean costs, 99.7-100.8 %
when the costs are made flat). So the line is the prior for rarely used widths and each width's own windows count
as they accumulate.

Replay, 32 seeds, token-weighted tok/s (GPU-like costs with a 10 ms rebuild unless stated):

| setup | n0 | n1 | n2 | n3 | n4 | n5 | n6 | oracle | round 2 | **round 3** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| host-RAM model, cap 4 | 24.84 | **27.41** | 26.29 | 23.47 | 19.72 | | | 28.05 | 98.7 % | **27.13 (99.0 %)** |
| all on the card, cap 6 | 102.79 | 119.35 | 130.26 | 142.83 | **147.67** | 138.28 | 132.74 | 152.70 | 93.8 % | **144.69 (98.0 %)** |
| host-RAM -> card, second half | | | | | | | | | 92.9 % | **97.7 %** |
| card -> host-RAM, second half | | | | | | | | | 98.3 % | **99.3 %** |
| requests 10x longer (host-RAM / card) | | | | | | | | | 100.3 / 98.2 % | **101.0 / 100.3 %** |
| clean costs (host-RAM 5 ms / card 1 ms) | | | | | | | | | 99.8 / 99.3 % | **100.0 / 99.6 %** |

After the review's fixes (below). Against the per-request oracle: 96.7 % (host-RAM), 94.8 % (card). Rebuild
sensitivity: host-RAM 5 / 20 ms 99.2 / 98.6 %; card 4 / 20 ms 98.9 / 96.9 %. Width changes on the 10x longer
requests: 7.6 / 9.5 per 1,000 windows (19-21 before the review). Before the review's fixes, without the warm-up tail
(only the first window after a change slower), the card reached 98.4 % and host-RAM -> card 98.5 %.

**The gate was not met on two counts.** The target was 98.5 % of the best fixed length on both setups and 98 % for the
second halves; the card reaches 98.0 % (98.1 % before the review's fixes) and host-RAM -> card 97.7 % (97.9 %). What is
left is mostly the cost of learning on a fresh slot whose width changes cost ~13 ms against ~16 ms windows: on the card,
auto spends 5.1 % of its time in the windows after width changes against 3.9 % for fixed n4 (which pays at request
starts and at the token budget's caps), 0.4 % on shadow draft steps, and ~0.4 % while the first request climbs from
width 1. About fifteen further variants (thresholds, block cadence, amortisation, probe and shadow rates, stricter
down-moves) all landed within the seeds' noise of 98.1 %. The decision (the orchestrator's) was to let the GPU decide:
the default stays off, so main carries no user risk. In the test those two checks are regression guards below the
measured values (97.5 % and 97 %), with the targets written beside them.

Fixed along the way: a request estimate restarted by an up-shift could stay anchored to the old text (one seed never
resumed drafting; the restart now counts for at most 4 samples); the switch penalty compared the settling windows
with the pooled estimate, whose line error read as a penalty (3.2 ms with no rebuild in the simulation, now 0.9-1.3);
three slowed windows in a row (one window in 20 slowed by other work makes that about once per 8,000 windows) moved a
width's time to the slowed level and could lock out the best width (5 in a row now; the slowed-window checks went from
a mean of 0.978 and a worst seed of 0.950 to 0.998 and 0.997).

**Review.** An independent review of this round (Claude Sonnet 5.5, read-only,
[`reviews/2026-12-spec-auto-v3--claude-sonnet-5.5.md`](reviews/2026-12-spec-auto-v3--claude-sonnet-5.5.md),
committed unedited) approved with should-fix items; outcomes:

| Item | Outcome |
|---|---|
| S1 the s.e. of two widths' time difference weighted the line's slope error by 1 - max(own weights): an unmeasured neighbour's move passed too easily | Fixed: the difference written out (own parts, the line's level and slope, misfit per line value) and propagated |
| S2 the gain's s.e. divided the acceptance part by E(m) and the cost part by T(n) on down moves | Fixed: the delta method on log rate(m) - log rate(n): the acceptance part over E of the longer width, the cost part over the geometric mean of the two times. The multiple-testing effect on down moves (several candidates) is not corrected; noted |
| S3 a probe kept its width on point estimates | Fixed: it stays only if it passes a move's test (gain beyond z s.e. and 1 %). Width changes on the long requests fell from 19-21 to 7.6 / 9.5 per 1,000 windows |
| S4 widths not measured lately priced at an old cost level under drift below 30 % | Fixed: their weight halves every 512 windows and they restart after 2,048. New test: costs rising 20 % over 6,000 windows, 99.5 / 99.8 % of the best. It does not single out the fix (without the ageing 99.3 / 99.7 %): in a single stream the probes keep the widths fresh |
| S5 early stops change the verify shape every window, unpriced | Fixed: the expected time adds the switch penalty times the chance that two successive windows differ. No replay variant with stops and rebuilds (the measured runs have no stops) |
| S6 ~20 switches per 1,000 windows on stationary long requests | With S3: 7.6 / 9.5; the limit tightened from 30 to 15 |
| S7 the replay is also the tuning set; the card's non-monotone table may be fitted noise | Not settled on the CPU. The GPU jobs of this round decide on the gate; a direct measurement of verify time against width on the card (fixed draft lengths with synthetic acceptance, so every window verifies its full width) would settle whether the dip is real; recommended, not in this round's jobs |
| S8 a failed probe marked its width as just left | Fixed: only moves (and a probe that stays) set it |
| M1 width 0 returns more slowly than its budget allows | Shadow drafts at width 0 up to 3 % of the time, at most 40 % of the windows: resuming after a median 30 / 49 windows (was 62 / 48); 5 % of the time cost 4 % of the throughput in hopeless text |
| M2 the width-0 stay margin fixed at 30 % | Now the move's test with z = 2 |
| M3 width 1 capped by the line's width-2 value | Capped by the blended width-2 time; the single-token caveat commented |
| M4, M5 the blend's variance assumes independence; misfit without a degrees-of-freedom correction | Noted, not changed (small; conservative elsewhere) |
| M6 one-key draft line's error in the wrong unit | Fixed: per step |
| M7 i.i.d. noise | Noted (the GPU runs carry the real correlation) |
| M8 the regime wipe is all-or-nothing | Noted; the restart now needs 5 far samples, and widths not measured lately fade anyway |
| M9 the start estimates had no prior | Fixed: 2 samples of the prior blended in |
| M10 the header comment stale | Rewritten |
| M11 the replay's warm-up matches SETTLE | Noted: the measured part is the first window; the round reports the sensitivity |
| M12 FAR drops fast samples too | Noted |

### Round 4: knowing when to quit

Round 3's controller on the GPU with a separate draft model (draft-simple; 12 prompts x 128 tokens, token-weighted):

| setup | no draft | best fixed | auto, two runs |
|---|---:|---:|---:|
| Qwen3-4B Q4_K_M + Qwen3-1.7B IQ2_XXS | **232.7** | n4 192.5 | 188.9 / 189.3 (81 % of no draft) |
| Granite-3 3B-A800M f16 + 1B-A400M Q4_K_M | **306.7** | n2 245.4 | 240.1 / 244.7 (78-80 %) |
| Qwen3-4B BF16 + Qwen3-1.7B Q4_K_M | 101.2 | **n4 172.1** | 171.3 / 171.7 (99.5-99.8 %) |
| the same, 18 layers on the card (host-bound) | 12.9 | **n6 41.7** | 41.05 / 41.01 (98.4 %) |

Where drafting wins, the length choice works; where it does not, auto kept drafting. Two causes:

1. **Width 0 cost more than a server without drafting.** The server feeds every target batch to the draft model
   (`common_speculative_process`: a draft decode per token, so that the next draft starts from the right context),
   with or without a draft call. With a 1.7B draft model behind a 4B target that is ~1.7 ms on a 4.3 ms token: round 3
   timed width 0 at 6.1 ms (Qwen Q4) and 4.7 ms (Granite) against 4.3 / 3.3 ms without a draft model, so even a slot at
   width 0 stayed at ~70 % of the no-draft rate.
2. **The move to width 0 demanded clear evidence** (16 samples in the request, two standard errors of the whole gain)
   however large the gap: the Qwen Q4 run's own last line said `0:166.6 1:155.1` tok/s and it stayed at 1.

Changes (after the review below):

- **A draft model left behind while the slot does not draft.** With `--spec-draft-auto`, a window without a draft call
  (width 0, or one the token budget or the context leaves undrafted) is not fed to a drafter that can catch up from
  token ids (`common_speculative_can_lag`: draft-simple on a text-only request; the n-gram drafters keep no context;
  not MTP, EAGLE-3, DFlash or DSpark, which read the target's hidden states), when the batch is the slot's own. The
  skipped tokens are fed at once, in batches (`common_speculative_catch_up`), before the next draft call (a shadow
  draft, a burst) and before a context shift (that window then untimed); a slot left behind that shares a batch with
  other slots catches up to its first row there. At a request's end the draft context stays behind: the next request
  catches up only the positions it reuses (a continued conversation; a new text reuses none), a prompt saved to the
  cache records how far its draft state reaches and a restore takes that over, a saved slot catches up first. A failed
  catch-up drops the draft sequence and stops drafting for the request; `--spec-draft-depth-max` bounds a catch-up.
  The catch-up's time counts in that window's draft time. A greedy check on CPU (`stories15M` pair, 1,500 tokens per
  request with context shifts): drafts made after catch-ups were accepted at 75.3 % against 76.8 % for a run fed every
  window (other widths, so a sanity check, not a measurement of equality; a context out of step drafts near zero).
- **Width 0 timed on target-only windows:** a width-1 time sample comes only from a window with no draft call in it or
  in the window before (a shadow draft, a drafter stopped at once, a draft model's upkeep around a draft call).
- **Shadow drafts at width 0 priced apart:** their extra time (the shadow window and the window after it over width 0's
  own time, signed samples) is measured, never below the draft call itself, and they get 3 % of the time at width 0 at
  that price (0.5 % once drafting is off).
- **The move to width 0:** with a predicted gain of 5 % or more it is judged like any other move (one standard error,
  half the acceptance's, no minimum sample count); below that, the clear-evidence rule stays. A probe of width 0 (its
  time not yet measured) needs the optimistic width-0 rate to win by 5 %, and goes home after two timed windows when
  even their reading leaves width 0 short of the current width by 5 %.
- **Quitting, where a shadow is dear** (a one-step draft call a quarter of a width-0 window or more: a small target with
  a separate draft model; with an MTP head or a large target the shadow drafts at width 0 cost at most 3 % and bring
  drafting back within a few dozen windows, as in round 3): at width 0, when the best drafted width's predicted rate
  stays more than 5 % below width 0's for 16 windows, drafting is off for the slot. Shadow drafts get 0.5 % of the time
  (about none), and a burst comes after 256 of the slot's windows, then 512, 1024, ... (at most 8,192). The count runs
  across requests (restarting it per request kept a slot off for every request shorter than 256 windows); it goes back
  to 256 when drafting paid again (a burst or a move ended the quit) and on a cost regime change, and a burst during
  which the text changed is retried after 256. A burst runs at the best drafted width, at least 2, for 8 windows and is
  judged on its own windows: the acceptance it measured (a weak prior), past its width extrapolated from the last
  measured position's conditional acceptance, the best drafted width under that against width 0 (the test of a move
  from 0). A passed burst moves to that width and seeds the request's estimates from its windows. (With a dear drafter
  width 1 can lose to width 0 on a text that longer widths draft well: a burst judged at its own width would never
  pass there, and from width 0 the slot otherwise climbs one width at a time.)
- Fixed on the way: a cost change that arrived during a probe restarted the probed width's time but was not taken as
  a regime change; when the probe then kept that width, the other widths' stale times inflated the line's misfit and
  froze every later move (one seed of the host-bound -> flat test settled at 95.4 % of the best). A probe or burst that
  keeps a width whose time restarted now declares the regime change.

**The replay gets the three setups** (round 4's profiles: per-request acceptance from the fixed runs, 12 requests;
verify(1) the run without a draft model, verify(w >= 2) fitted to the fixed rates, the draft calls as measured; a
width-1 window fed to the draft model costs `sync` more, 1.7 / 1.4 / 2.0 ms as round 3 measured; a catch-up costs one
sync plus a tenth of one per token and the window after a draft call a quarter of one: both assumed, not measured, and
swept below; GPU-like noise and outliers, a 1 ms rebuild as measured on these models). With clean costs the replay's
fixed lengths reproduce the measured rates within 1.1 %. 32 seeds, token-weighted tok/s:

| setup | no draft | best fixed | oracle | auto | gate |
|---|---:|---:|---:|---:|---|
| Qwen3-4B Q4 + 1.7B IQ2 | **218.65** | n4 174.42 | 220.40 | 210.90 (**96.5 %** of no draft) | 95 % |
| Granite 3B + 1B | **288.17** | n2 226.17 | 288.01 | 274.52 (**95.3 %**) | 95 % |
| Qwen3-4B BF16 + 1.7B Q4 | 95.32 | **n4 157.69** | 163.31 | 155.49 (**98.6 %**) | 98 % |
| the same, requests 10x longer | | | | 98.0 / 97.5 / 101.5 % | 95 / 95 / 98 % |
| spill 0 or 1 x sync, catch-up 0.1 x sync per token (short / 10x) | | | | Q4 96.3-96.5 / 98.0, Granite 95.2-95.3 / 97.5 % | 94 % |
| catch-up 0.3 x sync per token (short / 10x) | | | | Q4 95.5 / 96.3, Granite 94.1 / 95.8 % | 94 % |
| catch-up 1 x sync per token, not batched at all (not gated) | | | | Q4 92.2 / 90.9, Granite 90.3 / 89.8 % | |
| a server that feeds the draft model at width 0 (not gated) | | | | 76.9 / 76.9 % (Q4 / Granite) | |

The short-request sessions pay about 2.2 bursts per seed (the burst schedule now runs across requests, so a slot that
quit still tests drafting while serving short requests): 96.5 / 95.3 % against 97.8 / 96.8 % before the review, the
price of not staying off for good. Where the drafter cannot be left behind (several slots sharing batches, a media
request, an MTP, EAGLE-3, DFlash or DSpark drafter), width 0 keeps the drafter's upkeep: the "fed" row. The round-3
setups, against round 3: host-RAM model 99.1 % (99.0), card 98.4 % (98.0), host-RAM -> card 98.2 % (97.7), card ->
host-RAM 99.1 % (99.3), 10x longer 100.9 / 100.7 % (101.0 / 100.3), clean costs 100.0 / 100.1 % (100.0 / 99.6). The
gate for this round: where drafting does not pay, 95 % of the no-draft rate; where it pays, 95 % of the best fixed
length and not below the default length (`--spec-draft-n-max` 3); the round-3 checks stay as regression guards; the
Qwen BF16 guard at 98 % (round 3's GPU level less the replay's seed and library noise).

**Review.** An independent review of the round (Claude Sonnet 5.5, read-only,
[`reviews/2026-12-spec-auto-v4--claude-sonnet-5.5.md`](reviews/2026-12-spec-auto-v4--claude-sonnet-5.5.md), committed
unedited) found the draft-context lag sound on every path it constructed, with one must-fix; outcomes:

| Item | Outcome |
|---|---|
| M1 the catch-up at a request's end ran outside the gated rate (93.5-94.7 % with it counted) | Fixed: none at a request's end; the next request catches up only what it reuses, lag-aware prompt-cache entries; a server leak that did the same through the last undrafted windows found and closed (every window without a draft call now lags) |
| S1 a per-request burst countdown latched a quit slot off for short requests and repeated bursts in long ones | Fixed: the count runs across requests; new test (a slot that quit on a long hopeless text serves short good requests: drafting again in all 8 seeds) |
| S2 a failed catch-up left a gap | Fixed: the draft sequence is dropped and the slot drafts no more in the request; a bound at or before the lag no longer clears it |
| S3 the release-time catch-up on error, child and stateless paths, blocking all slots | Gone with M1 (no catch-up at release); a catch-up before a draft after a long lag still runs on the main loop (a limit, below) |
| S4 the catch-up fed past `--spec-draft-depth-max` | Fixed: bounded by it |
| S5 stale back-off after a non-burst exit; a shift during a burst doubled it; the shadow price spiral | Fixed: reset when a move ends the quit; retried after 256 after a shift. The spiral is by design where a shadow is dear (bursts are the probe there); quitting now only applies there |
| S6 assumed constants unswept, no check against the measured fixed rates, thin RNG-dependent margins, the "fed" fallback | Swept (table above; the realistic range gated at 94 %); fixed rates checked (within 1.1 %); the BF16 guard at 98 %; the fallback stated above |
| S7 the server tests did not show the lag ran | Per-request counters (windows not fed, catch-ups) asserted; a continued prompt, two parallel slots and a context shift after the slot quit (its catch-up logged) added; the coherence check on CPU above |
| S8 no direct tests of bursts, back-off, the quit across requests; the off-and-back limits loosened | Off-and-back now per kind of drafter: cheap shadows keep round 3's mechanism (no quit; limits 72 / 200, one flat seed at 181), a dear drafter quits and resumes at the first burst (median 82, the slowest at the second: 352); the quit-across-requests test |
| Minor: the sentinel, the probe-0 comment, the off path not byte-identical, catch-up time at a shift, cumulative counters, the 73.3 % claim | Fixed (a flag; the first step goes home at once; the block only with `--spec-draft-auto`; that window untimed; per-request counters; the claim reworded). The `ZERO_GAP` cliff, the slot vs request quit criteria, the burst pass test's leniency and `cost_regime` wiping draft times at width 0: noted, not changed |

A second review of the fixes and of the DFlash rollover below (Claude Sonnet 5.5, read-only,
[`reviews/2026-12-spec-auto-v4b--claude-sonnet-5.5.md`](reviews/2026-12-spec-auto-v4b--claude-sonnet-5.5.md), one local
path removed in this public copy) found no must-fix; the lag's fixes hold on every path it traced, and the rebuilt
window holds what a shift would have left for the kept positions; outcomes:

| Item | Outcome |
|---|---|
| S1 a child slot (`n_cmpl` > 1) kept its own stale lag | Fixed: it takes the parent's with the copied draft sequence |
| S2 a media request after a lagging text request marked the drafter broken | Fixed: draft-simple rebuilds its context for a media request itself; the lag is dropped there |
| S3 a later view could mark a draft context with a hole synchronized again | Fixed: not while the request's catch-up has failed |
| S4 the rebuild branch and the ring are not in the automated tests | Covered by a CPU check with a real DFlash pair (forced rebuild, small window, below), not by CI: a test model download; the plan is unit-tested |
| S5 the continued-prompt and parallel-slot tests asserted only on tokens | They now check the log: the continued request caught up what it reused, no failed catch-up |
| m1 a failed catch-up still drafted from an empty draft sequence | Fixed: no draft in that step |
| m4 the ring allocated for every sequence and copied every row | Fixed: per sequence on first use, only the rows that can survive |
| m5 a failed re-injection left a gap against the frontier | Fixed: an empty window at the frontier |
| m2 a burst cut by a request's end is lost; m3 the extrapolated tail can be optimistic; m6 the window knob also caps shiftable windows | m2: the burst is due again at the next request's first decision (requests shorter than a burst never finish one); m3: noted (a passed burst is corrected by the normal decisions); m6: intended (the shift comparison) |

**Auto against fixed lengths with draft-mtp.** Two larger models with experts in host RAM showed auto and fixed runs
at the same width far apart, in opposite directions: Qwen3.6-35B-A3B (embedded MTP) at width 3 ran 13 % slower per
window under auto than fixed n3; Gemma-4 26B-A4B with an MTP assistant head ran 51 % faster under auto than fixed n3.
Per request, at the same width and acceptance, each run's windows took either the same time as the other mode's or
25-75 % longer, in stretches of many requests (fixed n3 on Gemma: ~32 ms per window in requests 8-13, 50-61 ms in the
others; auto on Qwen3.6: 31 ms in requests 4-12, 38.5-40 ms from request 13 on), and only with experts in host RAM (a
DSpark drafter with everything on the card matched to 0.1 ms). Acceptance at the same width was the same: 2.06 accepted
tokens per window under auto against the 2.03 that the fixed runs predict for its mix of widths. So neither the
controller nor the fixed path costs this; a time-varying slowdown of the host-side expert work does. A probable cause,
not yet confirmed: power throttling of a background process on a CPU with performance and efficiency cores (ggml
lifts it per thread in its own thread pool, not for OpenMP's threads or the process). A server test pins the
controller to one width under a larger cap and checks that it drafts and verifies exactly as the fixed length.

**DFlash, DFlash2 and DSpark on a draft KV that cannot shift.** Their private draft window rolls over by dropping its
oldest positions and shifting the rest down, which an M-RoPE draft cache cannot do: the drafter refused to start ("...
requires a shift-capable draft KV cache"), so a Qwen3.8-27B target with its DFlash2 head never drafted. Such a cache now
rolls over by a rebuild: the window is cleared and its newest positions (at most 512, at most a quarter of the window)
are injected again at local position zero from their target features, which the drafter keeps per sequence in a ring
indexed by target position (n_embd_enc floats per kept position); the verification span is still reserved whole before
the rebuild, and a rebuild that finds fewer kept features (after a prompt-cache restore) keeps fewer. After a rollover
the draft attends over fewer positions than a shift would leave it, so its acceptance can dip until the window fills
again. `LLAMA_SPEC_DRAFT_WINDOW_REBUILD=1` forces it on a shiftable cache, and the lab knob `LAB_SPEC_DRAFT_WINDOW` caps
the window (tests). On CPU (Qwen3-4B Q4_K_M with its DFlash head, the window capped at 160 positions, a 320-token
request, two rollovers each way): a rebuilt window drafted on after both rollovers and accepted 18.7 % of its drafts
against 16.1 % for the shifted one; both gave the same tokens until the first rollover. Neither gave the no-draft run's
tokens: every DFlash run on this pair, without a rollover too, leaves them at the same token (24 of 320), a near-tie
that the batched verification decides otherwise on CPU, so the equality check is rebuild against shift. Making the
M-RoPE draft KV shift natively is the proper fix, a separate item.

### Logs

At the end of a request: `spec auto: windows by draft length: 0:3 1:120 2:5; now 1` (info). Every 10 s of use, and at
the end of a request, the estimates (`-lv 4`): width, windows, switches, the measured switch penalty, regime changes,
acceptance shifts, probe probability, the acceptance per position (blended, then the slot's own, then the request's
own with its sample count), the drafted share per position, the verify time per width and the draft time per step
count (the estimate used, then in brackets each width's own settled samples and location where it has any), and the
predicted tok/s of every length. Round 4: the end-of-request line adds the draft context's catch-ups (`draft
catch-ups 3 (412 tokens)`), and the estimates add whether drafting is off (with the next burst and the back-off), the
quits and bursts, and the shadow drafts' share of the time at width 0 with their measured cost each.

### Cost

The controller costs about 0.5-0.9 us per window at a cap of 6 and 1.2-2.4 us at 16 (plan and observe, decisions
included, in a live loop; printed by `test-spec-auto`; round 3 recomputes the pooled fits every window, and the range
is the machine's other load during the measurement), and the server adds three clock reads per window: under 0.01 % of
a 9-60 ms window. Shadow drafts cost one draft step in 5 % of the windows once settled, more while the next length is
close (at most 0.5 % of the time; at width 0 at most 3 %); the draft context also processes that step (its KV rows past
the verified ones are dropped as for any rejected draft token), and an MTP chained draft runs a chain one step longer,
whose graph shape differs from the plain window's. Probes cost the rate difference of a neighbouring width for 8 windows
and two switch penalties now and then.

### Tests

- `test-spec-auto` (CTest, no model): a simulated drafter and verifier with known per-position acceptance, early
  stops and times; the best fixed length is computed exactly. Scenarios: host-bound costs (best 1), flat costs (best 3,
  4 within 1 %), flat with 4 better than 3 by 2 %, flat with p-min stops, low acceptance (best 0), a block drafter
  (best: the cap), without shadow drafts, with n_max 2. The lengths it picks give at least 98 % of the best fixed
  length's rate (99.3-99.9 % in the runs, printed by the test), and the trace's own throughput is within 2 % (sampling
  noise included). After the costs and the acceptance change both ways it settles again within 600 windows (two seeds
  each). What a server feeds it besides clean samples: with no usable time at all (shared batches, unknown times) it
  holds its length without a switch; shared first and alone later, it settles once times come; with one window in 20
  slowed 2-5x its choices still give >= 98 % and no regime change fires for them; over requests of 60 windows (each
  first window untimed) it keeps its estimates. It respects n_min, n_max and the caller's limit, makes no shadow
  request when not allowed, and is deterministic for a seed. Round 2 added the replay above (the gate) and a request
  whose acceptance collapses and recovers, on host-RAM and card-like costs, 16 seeds: drafting stops after a median
  14 / 18 windows (at most 30 / 39) and resumes after a median 45 / 40 (at most 83 / 76). Its review added: no false
  shifts in a stationary text; one slow window at the first rebuild sample; lucky first requests; frequent p-min
  stops; slowed windows over 8 seeds; the near tie's share (0.95 at the better length). Round 3: the GPU-like replay
  (the gate above), off-and-back limits from the width-0 rule (stopping after a median 27 / 31 windows, at most 45 /
  49, against 36 / 64: ~10 samples for the shift test, then 16 in the request for width 0, then a block; resuming
  after a median 30 / 49, at most 69 / 128, against 72 / 160: shadow drafts in 40 % / ~30 % of the windows at width
  0), costs drifting up 20 % (99.5 / 99.8 % of the best),
  lucky first requests under the pooled-line start rule (positions seen 8 times, the time measured or predicted from
  two settled widths: 0 of 69 bad starts), the shadow estimate at the width a run settled on. Round 4: the three
  small-model profiles with a separate draft model (gated, see above), their 10x longer requests, the same without the
  draft model left behind (not gated), the assumed constants swept, the replayed fixed rates against the measured
  ones; off-and-back per kind of drafter (cheap shadows: stopping after a median 13 / 30 windows, at most 29 / 37,
  resuming after a median 30 / 53, at most 82 / 181, no quit; a dear drafter: stopping after a median 5, resuming at
  the first burst, a median 82, the slowest seed at the second, 352); a slot that quit on a long hopeless text serving
  short good requests (drafting again in all 8 seeds); a cost change during a probe (the host-bound -> flat seed).
- Server (`tools/server/tests/unit/test_speculative.py`): with `--spec-draft-auto` (lengths 0 to 6:
  `--spec-draft-auto-max` 6 below n-max 8) the tokens of three prompts, three times each, equal the no-draft run's,
  greedy and seeded sample-and-match; each request logs its windows by length, and more than one length is used;
  with `--no-spec-draft-auto` no such line appears and drafting goes on. Round 4: with a draft pair that pays little
  (~15 % acceptance) the slot stops drafting, its first request leaves the draft model behind and a later draft call
  catches it up within a request (the per-request log counts both), and the tokens equal the no-draft run's over two
  rounds of requests; a request that continues the last one (reusing its prompt and answer) gives the no-draft run's
  tokens; two slots generating at once complete; a context shift after the slot quit catches the draft context up
  first (logged) and gives the no-draft run's tokens; draft-mtp pinned to width 3 under a cap of 6 gives the same
  tokens and draft statistics as fixed n3, request by request. `test-dspark-legacy`: the rebuild rollover's plan.

### Limits

- The verify graph is rebuilt when the width changes (llama keeps one graph per context). The controller measures that
  cost, charges it to every move and lengthens its blocks where it is dear; with `--spec-draft-p-min` the verify width
  already varied per window before.
- Reacting to a jump of acceptance within a request takes ~10 samples of the first position; stopping drafting
  then takes a block (with a large predicted gain) or 16 more samples in the request (a small one). Once drafting is
  off (16 windows later, only where a shadow is dear) it resumes on the next burst (256 of the slot's windows, then
  twice as long after each failed one, at most 8,192) or sooner when the rare shadow drafts show the text changed: a
  text that turns draftable can wait for the current back-off. From width 0 the slot climbs one width at a time; with
  a dear drafter width 1 can lose to width 0 while wider widths win, so only a burst gets there (a cold slot that went
  to width 0 on such a text waits for its first burst). Jumps smaller than ~0.3 are followed by the request's moving
  average (~48 samples). A block can grow to 32 windows where a rebuild costs as much as a window.
- The draft model is left behind only for draft-simple on text-only requests, and only while the slot's batches are
  its own. A catch-up runs on the server's main loop before the slot's next draft call: after a long time off (a
  back-off of up to 8,192 windows) it feeds that many tokens at once, a batched draft decode during which no other
  slot decodes. A request that continues the last one catches up the reused positions before its prompt.
- With several slots generating at once, a window's time is shared, so time samples come only from steps where the
  slot was alone in the batch; a slot that is never alone moves only among widths it has timed before (a cold one
  keeps its starting length, 1). Acceptance is per slot.
- The greedy-equality server test compares a draft run with a no-draft run on a small model; the verify batch's
  numerics could make such a comparison differ at a near-tie on another machine (as it does on the large model
  above), as for every existing draft-vs-no-draft test.
- `--spec-draft-n-min` above the longest live length discards every draft (warned at start).
- Model-free: it does not know about an expert cache's hit rate; it measures the window times that result.

## 2. Reading a streamed table ahead (`--lazy-mode stream`)

Each ubatch already read its own rows at once when its inputs were set: every distinct row once, in file order,
adjacent rows merged into reads of up to 1 MiB, the reads spread over the stream's threads. What was missing is
overlap: a prompt's ubatch waited for its cold rows (about 0.5-0.7 s for a 512-token ubatch on a drive that serves
~12,000 random reads per second) before computing.

Now, once a ubatch's inputs are set and before it computes, the next ubatch of the same decode call is read ahead:

- `llama_memory_context_i::get_ubatch_next()` returns the ubatch after the current one (KV cache and hybrid memory
  contexts; null for the last one or other memory types);
- `llama_model::prefetch_streamed()` predicts its rows: `qwen4exp` hashes its n-grams exactly as `set_input()` does
  (one shared function), with the predecessors before the ubatch from the KV cells (which hold every ubatch up to the
  current one) and those inside it from the ubatch's own tokens (not in the cells yet). Embedding (image) ubatches are
  not predicted;
- `llama_tensor_stream::prefetch_rows()` hands them to a thread of the stream's own, which reads the rows missing from
  the cache (the same merged, parallel reads) into the cache under the stream's lock. The next ubatch's lookup waits
  for a read ahead in progress and finds its rows cached.

Outputs do not change: the next ubatch still looks every row up when its inputs are set (a row the prediction missed
is read then), and a cached row holds the file's bytes. Nothing is read ahead (and nothing predicted) without a row
cache, when the request's rows would not fit in it, or with `LLAMA_LAZY_STREAM_PREFETCH=0`. A failed read ahead is
logged once and dropped (a read on demand of the same rows reports the error); an exception on the read-ahead thread
stops reading ahead with a warning. The statistics lines add "read ahead: rows, reads, MiB, s". Rows read ahead
count as read ahead, not as used: a mispredicted row is read and never looked up. `t_total_us` ("time in the stream")
now includes a lookup's wait for a read ahead in progress, and the statistics calls take the stream's lock, so they
wait for a read in progress too.

API: `llama_lazy_stream_stats` gained `n_prefetch_rows`, `n_prefetch_reads` and `t_prefetch_ms` at the end of the
struct. The function fills the whole struct, so a program built against the old header must be rebuilt (the struct
has no size field).

Not covered: the first ubatch of each decode call (its tokens are known only to the caller), and decode steps (their
rows depend on the token just sampled).

**Tests.** `test-lazy-stream`: a run without reading ahead was added; in every run with a cache the prompt's second
and third ubatches are read ahead (74 of the 146 rows of the fixture), and all of them are used (rows read on demand
plus rows read ahead equal the rows read on demand without reading ahead); logits and n-gram embeddings stay equal
byte for byte to the mapped table in every configuration. `test-tensor-stream`: rows read ahead are the file's; a
thread reading ahead run after run beside a thread reading the same runs on demand reads every row once in all; a
stream destroyed with a request waiting or a read in flight shuts down; nothing is read ahead without a cache, beyond
its size, or when switched off.

## Review

An independent review (Claude Sonnet 5.5, read-only,
[`reviews/2026-12-spec-auto-stream-prefetch--claude-sonnet-5.5.md`](reviews/2026-12-spec-auto-stream-prefetch--claude-sonnet-5.5.md),
committed unedited) approved with should-fix items. Outcomes (fixes in `90ef7bb8b`):

| Item | Outcome |
|---|---|
| S1 the MTP chained draft changed without `--spec-draft-auto` | Fixed: it stops at the cap only when the cap is the live length (`n_max_live`); unchanged otherwise |
| S2 with no usable window time the controller probes forever on priors | Fixed: without a usable time in the last four blocks the length holds; tested (shared batches, unknown times, shared then alone) |
| S3 a checkpoint replay's time attributed to the first verify's width | Fixed: a window that needed a replay is not a time sample (its acceptance counts); does not arise on targets whose recurrent snapshots cover the draft |
| S4 the server-side failure modes and the integration untested | `test-spec-auto`: shared batches, unknown and slowed times, request boundaries; the server test checks the controller's per-request line (more than one length used, none with the off switch); the "0 to 8" comment corrected; the overhead bound loosened to 50 us |
| M1 the up-move bonus leans to longer drafts at ties | Halved to half a standard error (about the measured bias); the lean at exact ties documented |
| M2 unrelated server work in window times | Fixed: an isolated time more than 1.3x from a settled estimate is left out (three in a row count); tested with one window in 20 slowed 2-5x |
| M3 a planned window that never runs counted in the histogram | Fixed: counted when verified |
| M4 `--spec-draft-n-min` above the longest live length disables drafting | Warned at start; documented |
| M5 the flag listed for `llama-cli` | Kept: `llama-cli` runs the server's slots in process, so the controller runs there too (documented) |
| M6 n-gram drafters read a shadow token as rejected | Fixed: no shadow drafts with n-gram drafters |
| M7 `llama_lazy_stream_stats` grew without a size field | Documented: rebuild against the new header |
| M8 the prediction runs when nothing will be read ahead | Fixed: `prefetch_enabled()` checked first |
| M9 an exception on the read-ahead thread ends the process; the fit check ignored cached rows | Fixed: caught, reading ahead stops with a warning; a request must fit in the cache as a whole |
| M10 statistics wording and lock waits | Comments reworded; the waits documented |
| M11 no concurrency test of the read ahead | `test-tensor-stream`: read ahead beside reads on demand on two threads, a stream destroyed with a request waiting or in flight |
| M12 the shadow draft's draft-side cost; unverified figures | Cost section extended; the figures are printed by `test-spec-auto` |

## Validation on a GPU

- **Live draft length:** round 1 on the host-RAM placement 97.5 % and 94.8 % of the best fixed length; round 2
  96.2 / 98.3 % there and 91.4 / 91.8 % (0.5 head) and 92.4 % (0.67 head) on the card (section 1, rounds 2 and 3).
  Round 3 is pending on both placements.
- **Reading ahead:** cold prompt speed on the host-RAM placement (fresh servers alternating, 4 distinct 4,096-token
  prompts each, ubatch 512): 114.4 / 113.1 tok/s reading ahead against 112.2 / 111.8 without, +1.5 %. Time on the
  compute path in the stream 0.88 s against 2.20 s per 4 x 4,096 tokens; the same 760 MiB read either way (293 MiB on
  demand + 467 MiB ahead), no row read ahead in vain; hits 67.6 % against 15.9 %. The gain is small because the table
  reads are only ~1.5 % of a compute-bound prefill at ~113 tok/s on that drive (the estimate of 5-10 % was wrong). It
  stays on by default: no cost was seen.

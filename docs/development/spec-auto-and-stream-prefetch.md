# Live draft length and reading a streamed table ahead (2026-12)

Written by an AI agent (Claude Opus 5.5) on `feat/spec-auto-stream-prefetch` from `main` `611506042`; the controller
was reworked after its first GPU measurement on `feat/spec-auto-v2` from `b86568ef5` (section 1, "Round 2"). Two speed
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
  per number of draft steps (a least-squares line through the measured keys fills the unmeasured ones),

and picks the length n that maximizes E(n)/T(n): E(n) = 1 + sum of r[k] for k <= n; T(n) = the expected draft time of
the steps that run plus the expected verify time, over the distribution of the drafted length that d[] gives (a draft
that stops early ran one step more than it produced).

- **Acceptance follows the request, times the hardware.** Each acceptance estimate blends a conservative prior (the
  first position 0.5, each next one 0.6 of the one before; worth 2 windows), the slot's long-run estimate (a slow
  moving average over all its requests; worth at most 4 windows) and the current request's own (the mean of its first
  windows, then a moving average over ~24; worth at most 24). A request starts from the slot's history and is judged
  on its own text after a few windows. Within a request, a jump of the first position's acceptance (a fast average
  over ~6 windows moving 0.3 away from the request's estimate) restarts the request's estimates from the recent
  samples, so a text change is followed within a few windows. Times stay the slot's.
- **Where a request starts.** A cold slot starts at width 1. Every request starts at the best width the slot has
  measured (judged on the slot's own estimates). That costs nothing: the request's first window rebuilds the verify
  graph anyway, since the prompt's last ubatch had another shape.
- **Moves.** Every block of 4 windows the width may drop to any shorter length (all its positions are measured), or
  grow by one, when the move's rate over the next block, with one graph rebuild paid, beats staying by 1 %. The
  rebuild cost is measured: a window whose verify width differs from the previous window's (a move, a draft capped
  by the token budget or stopped early) is a rebuild sample (its time minus that width's usual time), not a time
  sample. The block then grows until a rebuild costs at most 3 % of it (at most 32 windows), so where rebuilds are
  dear against a window the width changes less often. llama keeps one graph per context; the CUDA backend keeps one
  CUDA graph per shape.
- **Shadow drafts.** Now and then the drafter is asked for one token more than is verified. When every verified token
  is accepted, the target's next token shows whether the extra one would have been: a sample of the next position's
  acceptance for one draft step, no verify width. Frequent (2 / (2 + evidence)) while that position has little
  evidence and the next length is within 5 % of the current one (only then can its acceptance change the choice),
  else 5 % of the windows; never more than 1 % of the window time; at width 0 a quarter of the windows: they are how
  drafting comes back. Exact for greedy and sample-and-match verification (the target's token at that position is the
  one it samples anyway); off for rejection sampling of a probabilistic draft, for synthetic acceptance, and with
  n-gram drafters (they adapt their own length to how much of their last draft was accepted, and would read the
  unverified shadow token as rejected). Because the next position is seen sparsely until the length moves there and
  densely after, its estimate reads low on average (by about half a standard error in the synthetic tests); the
  up-move is judged with half a standard error added, which at an exact tie leans towards the longer length.
- **Probes.** A shorter neighbour whose verify time was never measured, or a longer one while fewer than two widths
  are measured, gets a probe block of 4 windows (once two are, the line through them predicts a longer width, and a
  move there measures it). A neighbour not measured in the last 256 windows is probed again; otherwise a probe happens
  with a probability that starts at 15 % per decision and decays to 1 %.
- **Regime changes.** When the current width's time moves by 30 % from its settled value, every other width's time
  counts as unmeasured again (they are extrapolated, then probed), and the probe probability rises again.
- **Range.** From `--spec-draft-n-min` (0 by default: the controller may stop drafting when it does not pay) to
  min(`--spec-draft-auto-max` (6), `--spec-draft-n-max`). It never drafts more than `--spec-draft-n-max`, so the
  compute buffers and the recurrent state snapshots stay sized as configured; set `--spec-draft-n-max` to the widest
  window worth considering. The slot's context room and token budget cap each window as before.
- **Timing.** A window runs from the slot's step start to its next step's start, so its time covers the draft, the
  verify and the server's own work around them. Its time counts only when the batch held this slot's tokens alone (no
  other slot, no prompt) and the window needed no checkpoint replay (a target that rolls back by restoring a
  checkpoint and decoding the accepted part again; recurrent targets whose snapshots cover the draft, such as
  Flash-Next, never do); acceptance always counts. A time more than 1.3x away from a settled estimate is left out as
  an outlier (a window slowed by the server's queue) unless three come in a row (a real change). The first window of
  a request is not a time sample (its draft may carry the prompt's catch-up rows). Without a usable time for 32
  windows (the slot shares every batch with other slots or prompts), the length holds: nothing would tell the widths
  apart, and a probe would measure nothing.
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
2. Its first GPU measurement missed the target (round 2 below); the reworked controller has passed the CPU replay
   of that measurement but has not yet been measured on a GPU. The plan is to turn it on by default once it comes
   within about 1.5 % of the best fixed length on both placements on the GPU.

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
a shift detector within a request, a cold start at 1, every request starting at the slot's best measured width, moves
every 4 windows (longer where a rebuild is dear) with the measured rebuild cost paid, cheaper shadow drafts.

**The replay** (`test-spec-auto`, CPU). 24 held-out prompts back to back on one slot; per-request acceptance fitted
from fixed-n_max runs of the same prompts (cumulative acceptance per request at n_max 1-5 or 1-6, differenced);
window costs fitted so that every fixed length's expected rate equals the measured token-weighted rate; a graph
rebuild charged to every change of verify width; 16 seeds; token-weighted tok/s:

| setup (rebuild) | no draft | n1 | n2 | n3 | n4 | n5 | n6 | per-request oracle | round 1 | **round 2** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| host-RAM model, cap 4 (5 ms) | 26.20 | **29.08** | 27.83 | 24.91 | 21.04 | | | 29.65 | 28.75 (98.9 %) | **28.98 (99.7 %)** |
| all on the card, cap 6 (1 ms) | 109.55 | 129.30 | 142.90 | 158.34 | **165.50** | 154.67 | 149.83 | 169.45 | 161.09 (97.3 %) | **163.82 (99.0 %)** |
| host-RAM -> card on one slot, second half (cap 6) | | | | | | | | | 95.9 % | **98.3 %** |
| card -> host-RAM on one slot, second half (cap 6) | | | | | | | | | 98.1 % | **98.2 %** |

Gate: >= 98.5 % of the best fixed length on both setups (>= 98 % for the second halves): passed. The round-1 column
is the first controller in the same replay; it is kinder to it than the GPU was (98.9 % here, 97.5 / 94.8 % there), so
the GPU runs decide. Rebuild-cost sensitivity (not gated, the rebuild is measured on the GPU): host-RAM model 0 / 20
ms 99.5 / 98.6 %; card 0 / 4 ms 99.0 / 98.2 %. About 1.4-2.2 width changes per request; the controller's measured
rebuild matched the simulated one (e.g. 4.0 of 4.0 ms).

### Logs

At the end of a request: `spec auto: windows by draft length: 0:3 1:120 2:5; now 1` (info). Every 10 s of use, and at
the end of a request, the estimates (`-lv 4`): width, windows, switches, the measured rebuild cost, regime changes,
probe probability, the acceptance per position (blended, then the slot's own), the drafted share per position, the
verify time per width and the draft time per step count (values in parentheses are extrapolated), and the predicted
tok/s of every length.

### Cost

The controller costs about 0.7 us per window (plan and observe, decisions included; printed by `test-spec-auto`;
each plan weighs the next length for the shadow decision), and the server adds three clock reads per window: under
0.01 % of a 9-60 ms window. Shadow drafts cost one draft step in 5 % of the windows once settled, more while the
next length is close (at most 1 % of the time); the draft context also processes that step (its KV rows past the
verified ones are dropped as for any rejected draft token), and an MTP chained draft runs a chain one step longer,
whose graph shape differs from the plain window's. Probes cost the rate difference of a neighbouring width for 4
windows now and then.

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
  whose acceptance collapses and recovers: drafting stops 12 windows after the collapse and resumes 12 windows after
  the recovery. In stationary single streams without request boundaries the request estimate is noisier, so 2 %
  near-ties are resolved less consistently (the chosen lengths still give >= 98.5 %).
- Server (`tools/server/tests/unit/test_speculative.py`): with `--spec-draft-auto` (lengths 0 to 6:
  `--spec-draft-auto-max` 6 below n-max 8) the tokens of three prompts, three times each, equal the no-draft run's,
  greedy and seeded sample-and-match; each request logs its windows by length, and more than one length is used;
  with `--no-spec-draft-auto` no such line appears and drafting goes on.

### Limits

- The verify graph is rebuilt when the width changes (llama keeps one graph per context). The controller measures that
  cost, charges it to every move and lengthens its blocks where it is dear; with `--spec-draft-p-min` the verify width
  already varied per window before.
- Reacting to a text change within a request takes the block length plus a few windows of evidence (12 windows to
  stop and to resume drafting in the test); a block can grow to 32 windows where a rebuild costs as much as a window.
- With several slots generating at once, a window's time is shared, so time samples come only from steps where the
  slot was alone in the batch; a slot that is never alone keeps its starting length (1). Acceptance is per slot.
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

- **Live draft length, round 1:** on the host-RAM placement 97.5 % and 94.8 % of the best fixed length (section 1,
  round 2). The reworked controller is pending on both placements.
- **Reading ahead:** cold prompt speed on the host-RAM placement (fresh servers alternating, 4 distinct 4,096-token
  prompts each, ubatch 512): 114.4 / 113.1 tok/s reading ahead against 112.2 / 111.8 without, +1.5 %. Time on the
  compute path in the stream 0.88 s against 2.20 s per 4 x 4,096 tokens; the same 760 MiB read either way (293 MiB on
  demand + 467 MiB ahead), no row read ahead in vain; hits 67.6 % against 15.9 %. The gain is small because the table
  reads are only ~1.5 % of a compute-bound prefill at ~113 tok/s on that drive (the estimate of 5-10 % was wrong). It
  stays on by default: no cost was seen.

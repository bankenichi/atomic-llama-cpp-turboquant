# Live draft length and reading a streamed table ahead (2026-12)

Written by an AI agent (Claude Opus 5.5) on `feat/spec-auto-stream-prefetch` from `main` `611506042`. Two speed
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

- **Moves.** Every block of 8 windows the controller may move by one, towards the better neighbour, when that
  neighbour's predicted rate beats the current one by 1 %. The width changes only at block edges, so the verify graph
  is rebuilt once per change (llama keeps the last graph; the CUDA backend keeps one CUDA graph per shape), and the
  first window after a change does not count as a time sample.
- **Shadow drafts.** Now and then the drafter is asked for one token more than is verified. When every verified token
  is accepted, the target's next token shows whether the extra one would have been: a sample of the next position's
  acceptance for one draft step, no verify width. Frequent while that position has few samples, 5 % of the windows
  after that. Exact for greedy and sample-and-match verification (the target's token at that position is the one it
  samples anyway); off for rejection sampling of a probabilistic draft and for synthetic acceptance. Because the next
  position is seen sparsely until the length moves there and densely after, its estimate reads low on average; the
  up-move is judged with one standard error of that estimate added.
- **Probes.** A neighbour whose verify time was never measured (or not in the last 256 windows) gets a probe block of
  4 windows; otherwise a probe happens with a probability that starts at 25 % per decision and decays to 2 % as the
  estimates settle.
- **Regime changes.** When the current width's time moves by 30 % from its settled value, every other width's time
  counts as unmeasured again (they are extrapolated, then probed); when the first position's acceptance moves far from
  its estimate (more than three standard deviations of a fast estimate, at least 0.15), the acceptance estimates count
  as few samples so new windows dominate. Both raise the probe probability again.
- **Range.** From `--spec-draft-n-min` (0 by default: the controller may stop drafting when it does not pay) to
  min(`--spec-draft-auto-max` (6), `--spec-draft-n-max`). It never drafts more than `--spec-draft-n-max`, so the
  compute buffers and the recurrent state snapshots stay sized as configured; set `--spec-draft-n-max` to the widest
  window worth considering. The slot's context room and token budget cap each window as before.
- **Timing.** A window runs from the slot's step start to its next step's start, so its time covers the draft, the
  verify and the server's own work around them. Its time counts only when the batch held this slot's tokens alone (no
  other slot, no prompt); acceptance always counts. The estimates live with the slot across requests; the first window
  of a request is not a time sample (its draft may carry the prompt's catch-up rows).
- **Drafters.** Any: the length reaches the drafter as the per-draft cap that already limits drafts to the context
  room (`common_speculative_draft_params::n_max`). The MTP chained draft now honours that cap too.

### Default: off

`--spec-draft-auto` is off by default (`--no-spec-draft-auto` states it explicitly), for two reasons:

1. With it the draft length depends on timing, and the verify batch's numerics differ slightly from single-token
   decode, so greedy texts can differ between runs at near-ties (with any fixed length, 13 of 24 greedy texts of the
   host-RAM model differed from the no-draft run, with every head alike; repeats of one setting matched). Users who
   need bit-stable greedy output across runs keep it off.
2. It has not yet been measured on a GPU against the best fixed length on both placements above. The plan is to turn
   it on by default once it comes within about 2 % of the best fixed length on both.

### Logs

At the end of a request: `spec auto: windows by draft length: 0:3 1:120 2:5; now 1` (info). Every 10 s of use, and at
the end of a request, the estimates (`-lv 4`): width, windows, switches, regime changes, probe probability, the
acceptance and drafted share per position, the verify time per width and the draft time per step count (values in
parentheses are extrapolated), and the predicted tok/s of every length.

### Cost

The controller costs about 0.07 us per window (plan and observe, decisions included; `test-spec-auto`), and the
server adds three clock reads per window. Shadow drafts cost one draft step in 5 % of the windows once settled (about
0.1-0.4 % of the time on the setups above); probes cost the rate difference of a neighbouring width for 4 windows
now and then.

### Tests

- `test-spec-auto` (CTest, no model): a simulated drafter and verifier with known per-position acceptance, early
  stops and times; the best fixed length is computed exactly. Scenarios: host-bound costs (best 1), flat costs (best 3,
  4 within 1 %), flat with 4 better than 3 by 2 %, flat with p-min stops, low acceptance (best 0), a block drafter
  (best: the cap), without shadow drafts, with n_max 2. The lengths it picks give at least 98 % of the best fixed
  length's rate (99.3-99.9 % in the runs), and the trace's own throughput is within 2 % (sampling noise included). After
  the costs and the acceptance change both ways it settles again within 600 windows (two seeds each). It respects
  n_min, n_max and the caller's limit, makes no shadow request when not allowed, and is deterministic for a seed.
- Server (`tools/server/tests/unit/test_speculative.py`): with `--spec-draft-auto` (lengths 0 to 8) the tokens of three
  prompts, three times each, equal the no-draft run's, greedy and seeded sample-and-match; `--no-spec-draft-auto` keeps
  drafting.

### Limits

- The verify graph is rebuilt when the width changes (llama keeps one graph per context). Block switching keeps that
  to a few rebuilds per hundred windows; with `--spec-draft-p-min` the verify width already varied per window before.
- With several slots generating at once, a window's time is shared, so time samples come only from steps where the
  slot was alone in the batch; acceptance is per slot.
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
is read then), and a cached row holds the file's bytes. Nothing is read ahead without a row cache, when the missing
rows would not fit in it, or with `LLAMA_LAZY_STREAM_PREFETCH=0`. A failed read ahead is logged once and dropped (a
read on demand of the same rows reports the error). The statistics lines add "read ahead: rows, reads, MiB, s", and
`llama_lazy_stream_stats` gained `n_prefetch_rows`, `n_prefetch_reads` and `t_prefetch_ms` (at the end of the
struct).

Not covered: the first ubatch of each decode call (its tokens are known only to the caller), and decode steps (their
rows depend on the token just sampled).

**Test** (`test-lazy-stream`): a run without reading ahead was added; in every run with a cache the prompt's second
and third ubatches are read ahead (74 of the 146 rows of the fixture), and all of them are used (rows read on demand
plus rows read ahead equal the rows read on demand without reading ahead); logits and n-gram embeddings stay equal
byte for byte to the mapped table in every configuration.

## Validation on a GPU

Pending: auto against fixed lengths 1-4 on the host-RAM placement and 2-5 on the all-card student, and the cold prompt
speed of a streamed table with and without reading ahead.

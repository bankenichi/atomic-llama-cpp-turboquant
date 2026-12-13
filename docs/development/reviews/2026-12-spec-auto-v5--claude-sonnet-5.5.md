Written by Claude Sonnet 5.5 as an independent, read-only review of `--spec-draft-auto` round 5, commits `663cf0b5c` and `feb6b42b0` (parent `4e4672756`, branch `feat/spec-auto-v5`), 2026-12-09.

What I read: the full code diff `4e4672756..feb6b42b0` (`common/speculative-auto.{h,cpp}`, `common/speculative.{h,cpp}`, `common/arg.cpp`, `common/common.h`, `tools/server/server-context.cpp`, the server test and `utils.py`, the docs); the surrounding code (`observe`, `plan`, `set_gate`, `common_speculative_draft`, the draft-simple, MTP and DFlash loops, `spec_auto_record`); `tests/test-spec-auto.cpp` (`test_gate`, `replay_core`, `content_case`, `test_replay_content`, the confidence model). What I ran: `test-spec-auto.exe` twice before the coordinator's stop request (about 20 s each, all checks passed, once with `TEST_SPEC_AUTO_DESC=1001`). After the stop request I only read output files. The numbers below come from my first run and my `TEST_SPEC_AUTO_DESC` capture, and they match the docs table. Not done: no server, no GPU, no build, no real drafter confidences (none exist yet). Everything about real drafters is by reading code.

# Verdict

**Needs changes before the claim is made; the code is mostly sound and can stay.** I found no memory-safety bug and no indexing off-by-one in `step()`, `cut()`, the calibration samples (shadow and left-out pairing) or the DP in `set_gate`. I checked the DP monotonicity, the `first_q` interpolation (the formula is right), the stop-cost terms and the positions past the cap. The server pairing is right in the default greedy case.

The problems are these:
- The headline gate (>= 100 % of the best fixed width on the mixed session) is not demonstrated. It rests on an assumed confidence model, and the margin on Qwen3.6 "within requests" is 0.2 points.
- The gate-cut tokens are counted as rejections in the controller's per-position acceptance, which visibly distorts its estimates (measured below).
- The calibration is unsound under rejection sampling.
- The gate stays on during probes and bursts.
- Several checks cannot detect a broken gate.

# Must-fix

**M1. The round's gate is met only under the author's own confidence model, by a margin inside the stated seed noise, and the replay does not reproduce the problem the round was started for.**
- `tests/test-spec-auto.cpp:1197-1211` (models), `:1350-1354` (`conf_of`), `:2004-2037` (CHECKs).
- Measured (my run, and docs lines 529-542). Qwen3.6 "within requests":

  | confidence model | auto vs best fixed n3 |
  |---|---:|
  | moderate | 100.2 % (93.7 vs 93.5) |
  | strong | 102.5 % |
  | weak | 98.4 % |
  | uninformative | 98.6 % |
  | none | 98.7 % |

  - The no-gate controller, which is the "short memory" part the brief asked for, is at 98.5 % on Qwen and 98.4 % on Gemma. It does not reach the gate on its own.
  - The test file's own comment at `:1552` says variants of equal merit moved +-0.3 points across seeds, so 100.2 % is not distinguishable from 100.
  - Only the moderate model is CHECKed, and only for the two MTP setups, only for the per-request and within-request sessions. The weak, uninformative and none cases print results below the gate and nothing fails.
- The replay oracle is only +0.6 % (Qwen, 94.1 vs 93.5) and +3.6 % (Gemma, 92.5 vs 89.3) over the best fixed length. The GPU runs reported ~4-5 % for a per-content pick. So the replay profiles do not reproduce the loss that motivated the round. What lifts auto above the best fixed width is the per-token latent `a` leaking through `conf_of`. It is not faster adaptation to content.
- The model's mapping from `a` to confidence is the same in every segment (`conf_of` ignores the category). Real confidence-to-acceptance mappings change with content, for example code versus prose, or an MTP head that is more over-confident at depth. The single calibration table (256-sample memory, `calibrate()`, `speculative-auto.cpp:~540`) is therefore never tested against a content switch that moves the mapping.
- The replay seeds (1000+s, 32) and sessions are the same ones the constants were tuned on. The docs say so for FAST_MIN, the block length, the K_SLOT and carry choices, the cap `n_cur+1` and the gate_ready conditions.
- Fix:
  - State in the docs and the commit that requirement 2 is met only for an assumed confidence of skill ~0.25.
  - Hold out seeds (for example 2000+s) for the final numbers.
  - Make the check assert the weak model does not fall below the no-gate result, and that "none" equals it.
  - Add a replay variant whose calibration shifts with the category (for example gamma 1.0 in prose and 1.6 in code).
  - Consider `auto_gate = false` by default until the GPU traces exist. The skill test only guards the uninformative case. A confidence that is skilful on average but miscalibrated per text can cost more than 1-2 points.

**M2. Gate-cut tokens are recorded as rejections in the controller's per-position acceptance, the shift test and the burst statistics. Its estimates and its predicted rates are visibly biased once the gate is on.**
- `common/speculative-auto.cpp:1317-1321`: `r[k].add(n_accepted >= k)` for every `k <= plan_verify`. With the gate on, `plan_verify` is the cap (`n_cur+1`), so a position the gate cut counts as 0. The same holds at `:1322-1336` (`n_drafted < n_req` gives x = 0), `:1313-1315` (`d[k]`), `:1384` (`x1`, which feeds the CUSUM) and `:1474-1479` (burst acceptance).
- Measured (seed 1001, Gemma, end of request 23, from my `TEST_SPEC_AUTO_DESC` capture), same session gated versus not gated:

  | | gated | not gated |
  |---|---|---|
  | request-window acc/pos 4,5,6 | 0.00/8, 0.00/8, 0.00/8 | 0.23/22, 0.50/2, - |
  | blended acc/pos 4,5,6 | 0.15, 0.12, 0.03 | 0.25, 0.25, 0.24 |
  | predicted tok/s by length 3 | 80.6 | 84.8 |
  | predicted tok/s by length 4,5,6 | 79.1, 79.2, 77.3 | 82.3, 77.3, 74.1 |

  The gated controller's picture of the wider lengths is a policy-conditioned one: it is the survival probability of the gate's own cuts, divided by the cost of a full-width verify (`ms_of(n)` assumes all `n` tokens are verified). The shift test treats a stretch of position-1 cuts as an acceptance collapse. The replay's totals include this effect, so I cannot say it is net negative, but it is an unmodelled feedback: positions beyond `n_cur+1` are never sampled while gated, because shadows are folded into the cap.
- Scenario: a text where the calibrated Q_1 sits just under `th_in[1]` for a few windows gives n_drafted = 0 and x1 = 0 for each. CUSUM accumulates, the request restarts its estimates at ~0, width goes to 0 and the quit rule starts. That is the right answer only if the gate is right.
- Fix: for a gated window credit position `k` only for `k <= n_drafted`. Use the left-out token's outcome (`excl`) for position `n_drafted+1` where known (as the shadow is used) and skip the rest. Alternatively, keep today's definition but price the width with the gated survival and the observed key distribution, not `ms_of(n)`. Run the replay for both and compare on held-out seeds.

# Should-fix

**S1. The left-out-token sample is invalid when verification is rejection sampling (and with synthetic acceptance).**
- `tools/server/server-context.cpp:4439-4441` computes `shadow_ok` and passes it to `plan()`, but `plan()` sets the gate regardless (`speculative-auto.cpp:887`). `spec_auto_record` (`:495-497`) then pairs `excl` with the target's next token in every mode.
- Under rejection sampling the acceptance of the left-out token x is `min(1, p/q)`, not `next == x`. For example with p = q = 0.5 over two tokens, P(next == x) = 0.5 while the acceptance is 1.0. The low bins therefore calibrate too low (the samples are the only low-bin evidence), more gets cut, and the calibration reinforces itself. The same applies to the sampled DFlash2 path (`speculative.cpp:3180`), whose confidence is `probs[sampled]` under `temp`.
- Fix: in `server-context.cpp:4524` set `a.excl = NULL` when `!shadow_ok`, and in `plan()` do not set the gate when `!shadow_ok`. Without the left-out samples the calibration has only survivors (low bins never sampled), which is a second reason not to gate then.

**S2. The gate stays on during probes and bursts, and the verify-time samples starve.**
- `speculative-auto.cpp:887-897`: `ready` is true while `probing` or `bursting`, and only the cap bump is skipped. A probe at width m can therefore be cut to other keys. Its acceptance is counted as in M2 (`:1474`), its time lands on whatever key the cut produced, and the probe's decision (`decide`) reads `vkeys[m]`.
- Verify-time samples need `run_v > SETTLE` consecutive windows at one key (`:1439-1441`). With cuts varying the key, they thin out. In my gated Gemma capture (seed 1001, request 23, 1134 windows) the settled samples per width were 8, 23, 38, 78, 22, 70, 109 (~350 total, ~30 % of windows). The ungated run has 480 at width 3 alone. The line fit keeps working (it is linear), but `stale` and regime-change detection (`cost_regime`) run on far fewer samples, so a cost drift is seen late.
- Fix: switch the gate off (`on=false`, record only) during a probe and a burst, and add a test where costs drift 20 % under the gate (the existing drift test runs without confidences).

**S3. Several tests cannot detect a broken gate.**
- `tools/server/tests/unit/test_speculative.py` `test_draft_auto_gate_trace` never requires that the gate engaged. With a small draft model `gate_ready()` (`vfit.keys >= 2`, `penalty_n >= 3`, skill) may never hold, and the test passes with `excl == -1` everywhere. Assert at least one window with `excl in (0, 1)` or `drafted < n_req`, or report that it did not engage (xfail).
- The unit check for calibration (`test_gate`, ~`:850-885`) feeds confidences and sets `w.n_drafted = n_req`, so the shadow and left-out pairing in `observe()` (`:1361-1371`) has no unit test. Only the replay exercises it. A direct test: window with `n_verified = 2`, `n_accepted = 2`, `n_drafted = 2`, `excl = 1`, `n_conf = 3` must add exactly the sample (conf[2], 1). So must the shadow variant, and a rejection at position 2 must add exactly two.
- The block-drafter sessions (`gated = false`, `:2012`) have no CHECK, so "nothing below round 4" is unchecked there. They are new sessions with no round-4 baseline: Bonsai/DSpark 97.8-98.5 % and Qwen3.8/DFlash2 98.2-98.8 % of best fixed (the same as no gate within +-1.3 points). Add a floor against the no-gate result.

**S4. `own` is a size-equality heuristic.**
- `server-context.cpp:4519`: `draft.size() == g.n_keep`. A gated drafter whose result is cleared (n_min, `result.clear()`) followed by an n-gram drafter that happens to return `n_keep` tokens would be taken as the gate's own, and the confidences of other tokens would calibrate. It is rare but silent. When the gate keeps nothing at position 1 and an n-gram drafter then supplies a draft, the gate's cut is overridden anyway (`common_speculative_draft` tries the next impl), and the window loses its calibration sample.
- Fix: have the drafters mark the gate (`g.owner = impl type`, or `g.done = true` in `step`/`cut`) and compare `impl_last` to that.

**S5. `common_spec_conf_of` returns the top candidate's probability for a token not among the first 32 candidates (`speculative.cpp:52-60`).**
- That claims maximal confidence for an unlikely sampled token (rejection-sampling path, high temperature). Return the smallest listed probability, or 0.

# Minor

**N1.** `prev_verified` (`speculative-auto.h` member, set at `speculative-auto.cpp:1277`, `:1380`) is never read. Remove it.

**N2.** `LLAMA_SPEC_AUTO_TRACE` (`server-context.cpp:443`) opens the file in append mode once and never closes it. Several servers (or a restart) interleave into one file without a header or run id, and `a.task_id` is a per-process counter. Add a run id (pid or start time) to every line.

**N3.** MTP chained draft: with `dp.gate` set but `on == false` (before `gate_ready()`), the chain path runs and reports no confidences. The gate therefore never gets samples and never becomes ready in chain mode (`speculative.cpp:~3615`, `:4242`). This is consistent with the docs ("not used with the gate") but silent. Log it once at startup.

**N4.** The calibration has no samples below `--spec-draft-p-min` because those tokens stop the draft before `step()` (`speculative.cpp:1455-1475`). Those bins stay at their prior (the bin midpoint), and DP thresholds that depend on them are the prior's. Fine, but worth a line in the docs.

**N5.** The look-ahead's confidence distribution per position (`cdist`) is learned only from windows that reached the position, so it is optimistic for deep positions (the docs already list it among the limits).

**N6.** `first_q` returns `2.0` (never) as a double, stored in `float` thresholds. This is correct. `th_in`/`th_go` for `k = 0` are unset and unused. OK.

**N7.** Public repository: I grepped every added line of the diff for user and machine names, drive letters, a private project name, `/Users/`, and found none. The docs name models and setups only.

**N8.** `docs/.../spec-auto-and-stream-prefetch.md` line ~551-558 says "Elsewhere nothing moved below round 4" and lists the old replay cases. I could not verify that against a round-4 run (I did not build one). The old replay path is code-wise unchanged (`has_conf == false`, same RNG draw order as the removed code, same draft-time lookup), so I believe it, but the old CHECK thresholds stayed the same (nothing weakened in the diff's removed lines).

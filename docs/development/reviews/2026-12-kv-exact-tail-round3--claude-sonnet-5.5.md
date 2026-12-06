# KV exact tail: review round 3

Written by Claude Sonnet 5.5 (an AI model), as an independent read-only review. Nothing was built or run; the
diff `a5fff48d3..4abbdd731` (13 commits), the sources, the design note and the test logs were read.

## Verdict

**Fit for main.** There is no Critical finding. Every round-2 item is fixed as claimed, and I found no
correctness defect in the CUDA changes, the start-up refusal or the cache bookkeeping. Behaviour is unchanged when
the feature is off: the CUDA changes are reached only through ops that carry tail sources, the cache changes are
guarded by `has_tail()`, and the context changes by `kv_tail > 0`. The claims in the report match the logs I read
(CPU ctest 73/73 and 88/88; `test-backend-ops` CPU 28248/28248; Pascal 23896/23896; Blackwell 23950/23950 and
302/302 tail cases; both `test-kv-tail --gpu` sets OK, 16 and 23 of 27 type pairs resolvable on Blackwell as
reported).

Two Important findings concern the strength of the evidence and of a diagnostic, not the logits. Neither blocks the
merge; I would fix I-1 (a few lines) or record both as known limits.

## Round-2 items

- **I-2, scratch in the compute buffer: correct.** `fixup_per_P` in `launch_fattn` uses the same `ntiles_dst`
  and `ncols` as the reservation. The reservation covers every `ncols2` up to `min(8, next_pow2(gqa))` and every
  `ncols` from 8 to 64, so P = 2 always fits. The cap `P = min(P, fixup_size / fixup_per_P)` only lowers speed.
  The fallback to the pool is a safe, warned path. The two passes share the region, which is sound because they
  run in order on one stream. The region starts after `parts_begin + 2*budget + 4*128`, which covers the four
  padded `take()` calls.
- **M-1:** `nbatch_fa_max` is conservative (max over `ncols`) and unreachable on NVIDIA today (largest 128).
- **M-2/M-3, 16 MiB cap:** at most 8 MiB per pass. When a single block per row already exceeds that, `by_mem`
  clamps to 1 and the layout sizes the real need, so the cap never under-allocates. One block per row is a valid
  input for the merge kernel (`blocks_a/b` are indexed per row). It is exercised by the 1024-query cases on
  Pascal. Batch-invariant mode bounds the blocks for 8 queries for any batch of 1 to 8.
- **M-4:** the root causes (assignments reset by `ggml_backend_sched_reserve`; sources replaced by the split) are
  right, and reading the buffer from the cache is the right fix. The head-size-96 refusal fires on both GPU
  architectures, with `-fa on` and `-fa auto`.
- **M-5 to M-8:** as described. The min-heap is valid (`std::greater` on an ascending vector; push and pop are
  paired).

## Critical

None.

## Important

### I-1. `tail_may_miss` is cleared by a ubatch of another sequence (diagnostic silently lost)

`src/llama-kv-cache.cpp:2915` and `:2942`. The count of rows without an exact copy walks only the windows of the
sequences in the current ubatch, but `tail_may_miss` is one flag for the whole cache and is cleared as soon as that
walk finds zero (`tail_may_miss = n_missed > 0`).

Failure scenario (a server with several slots): slot A is rolled back deeper than the reserve (`seq_rm` sets the
flag). The next ubatch belongs to slot B; its walk counts 0 and clears the flag. Slot A's next ubatch then skips the
walk, so its window rows without an exact copy are read quantized with no warning and no count. Logits are the same
as with the old unconditional walk; only the warning and `llama_kv_tail_missed_total` are wrong, and the feature's
promise is that this case is reported. The report's note that "a missed copy that no listed operation caused would
be under-counted" understates this: the listed operations themselves are lost after one other sequence decodes.
The single-sequence tests (g), (h) and (k) cannot see it.

Fix: keep the flag per sequence (or per stream), set it for the `seq_id` of `seq_rm`, `seq_cp` (destination),
`seq_add` and `seq_div` (all sequences when `seq_id < 0`; all after a state read), and clear it only for the
sequences whose windows were walked. Add a test: seq A rolled back, a ubatch of seq B, then seq A, with the missed
count expected non-zero.

### I-2. The `--gpu` noise-aware rule: its second check is vacuous, and the first leaves large cases unchecked

`tests/test-kv-tail.cpp:785-793`. With x = GPU against CPU with the tail, y = the same without it, w = GPU without
the tail against CPU with it, `resolvable` means `w > 4*max(x,y)`. In that case `y + (w - y)/2 > 2x >= x`, so
`CHECK(x <= y + 0.5*(w - y))` can never fail. What detects "the GPU ignored the tail" in the resolvable case is the
first check (`x <= 2y + 1e-5`), because an ignoring GPU would give x close to w. The second check is dead code
that the header comment and the design note present as a criterion.

Coverage in the logs: on the Blackwell device 11 of 27 pairs (models set) and 4 of 27 (K-sensitive set) are
"below the device noise floor, not checked". That includes all q8_0 pairs, and every pair of the QSA model in the
default weights, where the tail effect (about 3e-4 to 2e-3) sits inside the 8e-4 noise. A GPU that ignored the
tail would pass those pairs. The Pascal run resolves nearly all of them (the K-sensitive set has one exception), and the
per-op cases pin the op, so the end-to-end risk is low, but the test does not do what its comment says on the
newer device.

Fix: delete the second check or replace it with a check that can fail. A device-independent option is to compare,
on the GPU alone, the tail context with the tail window covering the whole context against a plain F16 cache on the
same GPU (the noise cancels because both use the same kernels, and the CPU test already does the same comparison
at its own tolerance). Also state in the header comment which pairs are not checked on which architecture.

## Minor

### M-1. Nothing asserts that the stream-k scratch fallback is not taken

`ggml/src/ggml-cuda/fattn-common.cuh:1631-1643`. If a configuration ever under-reserved, the pass would silently
use the pool (one `GGML_LOG_WARN` per process). The "compute buffers did not grow" check
(`tests/test-kv-tail.cpp:796`) cannot see this, since the pool is outside the scheduler buffers. The logs I read
contain no such warning, so the reservation held in these runs; but a regression would be invisible to the suite.
Fix: capture that warning in the `--gpu` test (the log hook already exists there) and fail on it, or count the
fallback in a debug counter that `test-backend-ops` reads.

### M-2. Batch-invariant mode is changed but not tested

`ggml/src/ggml-cuda/fattn.cu:1183`. The 8-query bound applies for `Q->ne[1] <= 8`, while the vector routing in
this mode (line 800) also requires `Q->ne[3] == 1`. The extra cap for several streams is harmless, but no test
sets `GGML_CUDA_BATCH_INVARIANT`. Fix: one decode case at 1 and at 8 queries with the variable set, comparing the
two results for the first query bit for bit.

### M-3. Odd loop in the new op cases

`tests/test-backend-ops.cpp:15480-15490`: the `GGML_TYPE_TURBO3_0` iteration enters the head-size-64 loop only to
`break` on its first pass. Hoist the head-size-64 cases out of the type loop and iterate over the two types they use.

### M-4. M-1 refusal and the unreachable M-5 branch have no test

The "KV length not above one MMA block" refusal cannot be reached on NVIDIA today (documented), and the
"automatic check turned off" branch is unreachable through `llama_init_from_model` (documented). Both are fine as
guard code; a comment that they are untested would help the next person who changes the MMA configurations.

### M-5. Warning rate limit is untested

`src/llama-kv-cache.cpp:2947`. The doubling rule is simple, but no test counts the warnings (for example, two deep
rollbacks of equal size should warn once). Low value; note only.

## Checks that found nothing

- Memory accounting: the sum of the padded regions is bounded by `2*budget + 4*128` for every graph within the
  budget, and larger graphs size themselves; the largest reserved graph therefore dominates, as the design note says.
- Refusal on every backend path: split-only graphs of 1, 2, 3, 8, 16, 64 and the full ubatch queries, for one
  sequence and all of them. Host-resident caches and layer-split CPU layers are not refused (tested). The kernel
  choice that varies by query count is covered by those widths; the choice by KV length cannot reach an unsupported
  state on NVIDIA because every KV length is a multiple of 256 and above the largest KV block (128).
- Off by default: `launch_fattn` takes the new `parts_fixup` path only with `parts`, and the other branches are
  textually unchanged; no allocation moved for ordinary ops.
- Free-slot order: slots are still handed out lowest first, so the state save and restore run lengths are the same
  as in round 2 (missed counts 28, 112 and 424 unchanged).

## Not verified

Volta, Turing, Ampere, Ada and AMD MMA paths have not run the tail (the design note says so). Speed and memory on
a real model after the reservation change were not re-measured, as the report states.

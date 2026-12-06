# Review, round 2: exact KV tail (fix round)

Written by an AI model (Claude Sonnet 5.5, Anthropic), as an independent read-only review. It was not written by the
author of the code. Nothing was built or run for this review; it rests on reading the diff
(`ac1cf829c..bd1040e60`, 13 commits), the implementer's round-2 account, and the logs of the RTX 5080 GPU slot and the
quality/speed sweep on a real IQ3_XXS MoE model that were supplied with the task.

## Verdict

Approve with one condition. I found no Critical defect. The new design of the CUDA op (two plain FlashAttention
passes, each leaving partial results, merged by `flash_attn_combine_two`) is correct as written, and every round-1
finding I-1..I-5 and M-1..M-8 has a fix that does what it claims. The one thing that blocks calling the branch
"green" is the `test-kv-tail --gpu` criterion `2x <= z`. I read it as a wrong test rule, not a defect of the code
(Finding I-1 below). Fix the rule (small, test-only), then it is fit to merge into the integration branch. The
remaining items are Minor or are test-coverage gaps that I would accept as known limitations of an
off-by-default, experimental option.

Off-by-default behaviour: with `--kv-tail 0` nothing in the CUDA path changes. `launch_fattn` takes the old
branches (`parts == nullptr`), the stream-k fixup template defaults to `to_parts = false` and receives a null
pointer it ignores, and the tile kernel's `dst_meta == nullptr` test is equivalent to the old `gridDim.y == 1` test
because the plain path allocates the meta buffer only for `parallel_blocks > 1`. The one visible change with the
option off is the reordering of `llama_context_params` (fields moved to the end, M-6), which is an intended ABI
change inside this fork.

## What I checked, per round-1 finding

| Round 1 | Result |
|---|---|
| I-1 per-token F16 conversion | Fixed. The union/conversion path is gone. Both passes call the normal dispatcher with the partial-result request set; the body pass is the plain op (in-place quantized MMA, vector kernel, tile kernel), the tail pass is a plain F16 op over mask columns `[n_kv, n_kv + n_tail)` without sinks. Details below. |
| I-2 `--split-mode tensor` | Fixed (`llama-context.cpp`, refusal before `tail_enable`; tested over a CPU meta device). |
| I-3 counter/log, fixed reserve | Fixed: `--kv-tail-reserve`, default `max(64, N/8)`, `llama_kv_tail_missed[_total]`, perf line. Counting window is `(p_lo - N, p_hi]` per sequence, evaluated after slot assignment, which is the right set. |
| I-4 test gaps | Mostly closed (streams, batch vs token, slot recycling, shared positions, quantized-K QSA, 102 new backend-ops cases). Remaining gaps listed under "Coverage". |
| I-5 state transfer | Fixed. Write and read build the same run list from the same row order (reads treat rows without a slot as skipped runs); file format unchanged. Lowest-first slot hand-out makes the runs long. |
| M-1 whole-cache warning | Done (`tail_enable`). |
| M-2 one side exact | Done: refused per layer when exactly one of K/V is exact. |
| M-3 pool buffer | Mostly done: the F16 pool buffers are gone; a smaller pool allocation remains (Minor M-2 below). |
| M-4 CPU fallback | Done as a refusal; see Minor M-4 for what it can miss. |
| M-5 FA auto-off cause | Done. |
| M-6 struct order | Done. |
| M-7 dense QSA exclusion upload | Done and sound: `get_rows` from the selection followed by padding, `set_rows` of `-inf` into the same flat buffer; all indices are distinct (each slot maps to its own cell or its own padding element), so `set_rows` has no write-order dependence, and the write is ordered after the gather by the data dependency `neg -> set_rows`. |
| M-8 InnerQ | Assertion only (see Minor M-6). |

### I-1 design, in detail

* Merge arithmetic. `flash_attn_combine_two` takes the max over both passes' per-block maxima (initialised to
  `-FLT_MAX`), weights each partial result and each denominator by `expf(m_l - m)` and divides. This is the standard
  log-sum-exp merge. A pass in which a row is completely masked leaves `(-FLT_MAX/2, 0)` and a zero accumulator
  (vector/tile) or a zero-weight stream-k entry (`diff < SOFTMAX_FTZ_THRESHOLD` gives scale 0), so it contributes
  exactly nothing. A row masked in both passes would give `0/0`, but the plain op has the same property and such a
  row cannot occur (a query always sees itself).
* Sinks. They live in the body pass only. In the MMA kernel the sink is added by the block that finishes the tile
  (`!is_fixup`), whose meta and partial result go to the fixup kernel together with the other blocks', so the sink
  enters the denominator exactly once. For a row whose body is wholly masked (all in the tail) the body pass returns
  `(sink, 1)`, which merges correctly.
* Mask boundaries. The body mask is a view of columns `[0, n_kv)`, the tail mask a view of `[n_kv, n_kv + n_tail)`
  with a column offset of `n_kv * 2` bytes; `n_kv` and `n_tail` are required to be multiples of `FATTN_KQ_STRIDE`
  (256) by `ggml_cuda_flash_attn_ext_tail_supported`, so the view stays 16-byte aligned and the row stride is the
  original one. No column belongs to both passes or to neither.
* Stream-k with partial results (`fattn-common.cuh`, the `stream_k && parts` branches). With `P >= 2` CUDA blocks per
  output tile the block boundaries are `floor(b * iter_k / P)` inside each tile's `iter_k` range (the kernel's
  `kbc` arithmetic reduces to that when the grid is `ntiles_dst * P`), so every block covers a strict part of one
  tile and every tile has exactly `P` blocks. Hence: the first block of a tile writes to the fixup buffer
  (`is_fixup`), middle blocks too, and the last block writes its unnormalised result to `dst` (`needs_fixup`), which
  is exactly what `flash_attn_stream_k_fixup_uniform` reads as `*dst` before folding the others in. The only change
  to the fixup kernel is to skip the division and emit `(max, rowsum)` to `meta[(seq*ne01 + token)*ne02 + head]`,
  the same indexing as `flash_attn_combine_two`. `used_blocks = 1` is then true per row. The assertion
  `ntiles_KV >= 2` holds for the head sizes the tail accepts: the MMA configurations for head sizes 64/128/256 use
  `nbatch_fa <= 64`, and the supported check requires `n_kv, n_tail >= 256`.
* In-place merge into `dst`. For the MMA body pass the partials sit in `dst` itself (`a_in_dst`) and the combine
  kernel reads and writes the same element in the same thread, with one entry per row, so there is no cross-thread
  hazard. The second pass never touches `dst`.
* Scratch. Both passes' own scratch (F16 copies for the tile kernel, the vector kernel's F16 fallback) is taken
  as `max(alloc(body), alloc(tail))` and shared, since the passes run in order on one stream; partial results are
  placed after it at 128-byte-aligned offsets. The pool allocation of the stream-k fixup buffer is freed at the end of
  `launch_fattn` and reused by the second pass on the same stream, so there is no overlap.
* Sparse path. `shall_use_sparse` is gated on `n_kv_max > 256` for a pass with partial results, which keeps the
  two-KV-blocks-per-tile requirement. The bound `n_kv_max` is the whole op's bound; each pass sees at most that many
  finite columns, so it is a valid bound for both. In practice only the body can reach the gather (it needs 4096+ K
  rows, the tail pass needs the same), which matches the test comment.
* Rollback, state transfer, recycling. The kernel work is stateless with respect to those; they are handled in
  `llama-kv-cache.cpp` and exercised by tests (g), (h), (j), (k).

## Findings

### Critical

None.

### Important

**I-1. `test-kv-tail --gpu`: the rule `2 * d_xb <= d_tail` is the wrong criterion; the code is not at fault.**
`tests/test-kv-tail.cpp:772`. Reading the slot logs: on the RTX 5080 the logit difference GPU-vs-CPU is about
7.7e-4 to 9.3e-4 for every model and type pair, with the tail (x) and without it (y) alike (for example llama
q8_0/q8_0: 7.78e-4 with, 8.67e-4 without; q4_0: 7.76e-4 vs 7.86e-4; qwen4exp q4_0: 8.11e-4 vs 7.96e-4). The effect of the
tail on the GPU (z) is 1.4e-4..1.0e-3 for q8_0 and for the QSA model, i.e. at or below that floor, so `2x <= z` cannot
hold there. All 7 failures in the synthetic-weights run and the single failure in the "weights 0.4" run (q8_0 plain:
x = 3.76e-3, z = 6.69e-3, ratio 1.8) are of this kind; every pair with a visible effect (q4_0, turbo, q8_0/turbo2 on
the plain and hybrid models, z = 1.3e-2..5e-2) passes with a wide margin. The floor is the same with and without the
tail, so it is not caused by the tail; it is the F16 arithmetic of the MMA kernels (Q, K, P in half precision) and of
the F16 matrix products, whereas the Pascal card used for the first round runs the F32 vector/tile kernels and
sits near 1e-6. The first rule (`x <= 2y + 1e-5`) passes everywhere and is the meaningful regression check: the
tail path on the GPU is as close to the CPU as the plain cache is.
Suggested replacement, using values the test already computes plus one more distance (no new contexts needed):
 * keep `x <= 2*y + 1e-5`;
 * add `w = max_rel_diff(c, a)` = GPU *without* tail against CPU *with* tail ("a GPU that ignored the tail");
 * the tail is demonstrably acting on the GPU when `x <= y + 0.5*(w - y)` (the GPU-with-tail result lies closer to
   the CPU-with-tail result than to a tail-less result), but only assert it when the effect is resolvable:
   `w > 4 * max(x, y)`; otherwise print "tail effect below the device noise floor, not checked" and do not fail;
 * to keep the check informative on this class of device, use a more sensitive configuration for the `--gpu` run
   (the 0.4-weights set already does; for the QSA model a longer tail/smaller selection, or turbo2 for K) so that
   the resolvable branch is taken for most pairs;
 * the per-op equality of the two passes is already pinned much more tightly by the 238 + 102 `test-backend-ops`
   tail cases (NMSE-level, GPU against CPU), which passed here.
One observation, not a defect of this branch: on the hybrid model, plain turbo3 on the GPU is 4.7e-3 from the CPU
while the same cache with the tail is 8.2e-4 (the tail improves agreement); the plain turbo dequantisation on the GPU is
the noisier path.

**I-2. The two CUDA passes' scratch is not fully inside the reserved compute buffer.**
`fattn-common.cuh:1629` (`dst_tmp_meta.alloc(...)` in the `stream_k && parts` branch) and
`fattn.cu:1170` (`ggml_cuda_fattn_tail_max_blocks`, 16 MiB per pass). Round 1's M-3 complained about pool buffers
outside the reserved compute buffer. The F16-union buffers are gone, but each MMA pass still takes a pool allocation
of `blocks * ncols * (2 + DV/2)` float2 for the stream-k fixup, with `blocks >= 2 * tiles`; for a 512-query ubatch
with 32 heads at DV = 256 that is of the order of 30 MiB per pass, allocated at run time from the pool and not part of
`ggml_cuda_flash_attn_ext_get_alloc_size`. The plain op allocates the same kind of buffer only when its stream-k
split is fractional, so the tail adds a persistent requirement. The measured peak (about +54 MiB with the tail at 32k,
q4_0) includes it, so memory planning that sums the logged compute buffers will underestimate by roughly this amount
on cards sized to the margin. Suggested fix: add the fixup size to the layout (reserve it behind `dst` and pass it to
`launch_fattn` as the fixup buffer when `parts` is set), or state the figure in the design note's memory table.
This is Important only because the project's own memory plans are tight (a desktop sharing a 16 GB card); it is not a
correctness issue.

### Minor

**M-1. A hard `GGML_ASSERT` instead of a refusal for the two-block requirement.**
`fattn-common.cuh:1620` (`ntiles_KV >= 2`). It holds for the configurations that exist today (nbatch_fa <= 64 for head
sizes 64/128/256), but `ggml_cuda_flash_attn_ext_tail_supported` does not check it, so a future MMA configuration with
`nbatch_fa = 256`, or a sparse `n_kv_max` of 257..., would abort the process mid-decode rather than fall back or
refuse at load time. Make `tail_supported` return false if the pass's `nbatch_fa` exceeds `K->ne[1] / 2` (or add
the same bound to `shall_use_sparse`).

**M-2. Sizing of the partial-result region depends on the kernel selection at reserve time.**
`fattn.cu:1170-1240`. `blocks_a/blocks_b` and `a_in_dst` are computed from `get_best_fattn_kernel` at allocation
time and recomputed at run time for the same node, so they agree, and the allocator asks for the size of each
actual graph. But the decode graph (up to 16 MiB of vector-kernel partials per pass at 32 heads x DV 256) and a
3-8 token verification graph can each need more than the prompt graph's single-entry-per-row layout. This is
handled by the scheduler growing the buffer, but at a moment the user does not expect. Worth checking the
real-model logs for "compute buffer ... does not match" or reallocation lines; I could not see them in what I was
given. Cheap mitigation: cap the combined partials at 16 MiB instead of 16 MiB per pass.

**M-3. Batch-invariant mode is not respected by the new MMA path.**
`fattn-common.cuh:1621-1623`. `P` depends on `ntiles_dst` (and thus on the batch size), so the order in which the two
or more blocks of a tile are merged varies with the batch; the existing parallel-blocks path honours
`ggml_cuda_batch_invariant()` through `ntiles_dst_eff`. Only relevant if batch-invariant mode is combined with a tail;
either refuse that combination or compute `P` from the single-tile count in that mode.

**M-4. The "would run on the CPU" refusal inspects only the last reserved graph.**
`llama-context.cpp:729`. It loops over `get_gf_res_reserve()->get_fused_nodes()`, i.e. the worst-case prompt graph. Whether
the CUDA backend accepts the tail op depends on shapes (selector result for 1, 3-8 and prompt-sized queries), so a
configuration that is accepted for the prompt graph but not for the decode graph would still run its decode steps on
the CPU with the cache across the bus. Run the check after each of the reserve passes (prompt, decode, the
speculative width if configured), or fold it into `resolve_fused_ops`, which already reserves per probe. It is also
unverified on a device: no model with an unsupported head size was run.

**M-5. Unverified paths.** The M-4 refusal and the M-5 message are read-only changes (the implementer says so); no run
exercised them. They are small, but a unit-level check with a head size of 80 or 96 (where the CUDA tail has no
combine kernel) would take a few lines and pin both.

**M-6. The InnerQ guard is vacuous.**
`llama-graph.cpp:3308`. `turbo_innerq_scale` is a local initialised to `nullptr` two lines above, so the assertion
cannot fire and compilers may warn about the constant condition. It is a tripwire for whoever re-enables InnerQ; say
so in the comment, or move the check next to the place the scale would be set.

**M-7. Host-side cost per ubatch.** `llama-kv-cache.cpp:2815` sorts the free list when it is not sorted
(every decode token after the window starts moving: one slot freed, one taken), and the missed-rows count walks the
window's `seq_pos` entries (up to N map nodes) per sequence per ubatch. Both are microseconds to tens of
microseconds at N = 1024..4096, negligible against 38 ms per token here, but they scale with `n_seq` in a server.
A min-heap for the free slots and an incremental miss count would remove both; not needed now.

**M-8. Log volume.** The warning "rows inside the window have no exact copy" fires whenever the per-ubatch count grows.
A server with speculative decoding whose rejections routinely exceed the reserve will print it per rejection. The
default reserve (>= 64, N/8) makes that unlikely; consider a rate limit.

## Coverage

What the evidence shows. All 238 tail cases, plus the filtered groups (vector 16, MMA decode 9, MMA 3-8 queries 38,
MMA prompt 25, mask scan 4, sparse 8 tail cases in a filtered run that also contains non-tail cases) and the whole
operator suite (23,886/23,886) passed on sm_120; I recounted the "OK" and tail-case lines in the logs and they match
the orchestrator's numbers, with no FAIL line anywhere. The quality sweep is consistent with a correct merge: with the
tail, q4_0 KLD falls from 0.01515 to 0.00849 and turbo4/turbo3 from 0.03572 to 0.01296 (top-1 agreement 95.32 % to
96.37 % and 92.58 % to 95.47 %), at +54 MiB of peak card memory and speed within about 0.5 % (q4_0 decode 26.22 to
26.28 t/s, prompt 138.0 to 138.8 t/s; turbo4/turbo3 decode 22.46 to 22.30, prompt 141.0 to 140.4). The KLD on the real
model is a good end-to-end check that the merge is unbiased; it would not catch a small systematic error in one head
size or GQA ratio.

Still missing, in order of value:

1. **Other architectures of the MMA path.** Only sm_120 ran the stream-k partial results and the in-place quantized
   MMA body. The kernel has distinct branches for Volta, Turing (including the `cols_per_warp == 8` meta writes),
   Ampere/Ada and AMD (MFMA/WMMA), and the fixup relies on the exact `needs_fixup/is_fixup` meta writes of each. One
   Turing or Ampere run of the filtered groups (`mma decode`, `mma 3-8`, `mma prompt`) would close most of this.
   Until then, document the tail as validated on the Pascal vector/tile path and on Blackwell consumer MMA.
2. **Shapes outside the grid.** The new MMA cases use head size 128/256, GQA 1/4/8, `nh = 2` and (except
   the two older `ns = 2` cases) one stream. Missing: head size 64 on MMA, GQA ratios that are not powers of two
   (3, 5, 6), `ns > 1` together with `nb >= 8`, and a mask-scan case with `ns > 1` (the scan is enabled by
   `Q->ne[3] > 1`). The sequence term in the stream-k meta index is covered only by the `nb = 35, ns = 2` case.
3. **The GPU model-level tests.** `test-kv-tail --gpu` covers only a 120-token prompt and 16 single tokens with a
   16-row tail; it does not exercise state save/restore, rollback or slot recycling on the GPU, nor a multi-GPU layer
   split (where the cache and the op can sit on different devices and the M-4 refusal matters).
4. **A long-context regression on the GPU against the CPU-verified reference.** The sweep gives statistics, not
   an equality check; a single 8k-context logit comparison GPU-with-tail against CPU-with-tail on the small fixture
   models (cheap) would catch drift at the sizes where `P`, the sparse gate and the mask scan all engage.
5. Reserve-size mismatch (M-2) and the memory figure (I-2) are not asserted anywhere.

## Fitness to merge

Yes, after the test rule in I-1 is replaced (a few lines in a test file) and, preferably, I-2 is either fixed or
documented. The code paths are off by default and untouched when the option is off; the on-path is covered on CPU in
CI, on the Pascal vector/tile kernels by the previous round, and on sm_120 by the slot run; and the end-to-end
quality and speed numbers are consistent with a correct, cheap merge. The residual risk is architectural coverage of
the MMA stream-k path (Coverage item 1), which is acceptable for an experimental flag if the design note says which
architectures were validated.

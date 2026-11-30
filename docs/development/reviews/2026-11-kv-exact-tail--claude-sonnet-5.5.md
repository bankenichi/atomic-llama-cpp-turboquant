# Review: exact KV tail (`--kv-tail`, `--kv-head`), branch `feat/kv-exact-tail`

Written by an AI model (Claude Sonnet 5.5, Anthropic) acting as an independent code reviewer. Date of review: 2026-11-30.

Scope: the nine commits `169547a37 ggml: FLASH_ATTN_EXT with an exact KV tail (second F16 K/V source), CPU` through
`6cb0aa47a docs: kv-exact-tail lists the K-sensitive and GPU modes of test-kv-tail` (tip `6cb0aa47a`) on top of the
integration branch: ggml op extension, CPU and CUDA kernels, the llama KV cache / graph / context changes, state
save/restore, the new tests, and the design note `docs/development/kv-exact-tail.md` including its KVarN section. Metal,
Vulkan and SYCL were not reviewed. This is a reading review of the diff and the surrounding code plus two CPU-only test
runs; nothing was built, nothing ran on a GPU, no source file was changed.

## Verdict

1. **Fit to merge as is: no.**
2. **Fit to merge after the listed fixes: yes.** I found no defect in the exact/quantized selection logic, the slot
   bookkeeping, the state format or the off-by-default behaviour. Four Important items need a decision or a fix first:
   I-1 (decode cost of the CUDA path on recent GPUs, contrary to what the implementer expects), I-2 (tensor split mode is not
   refused), I-3 (a documented diagnostic does not exist, and the rollback reserve is fixed), I-4 (untested code paths).
3. **Not yet: only for the CUDA prompt/decode path on Turing and newer**, which has never run anywhere; treat it as unverified
   until the GPU commands in the implementer's list have been run (see "Not checked").

## Findings

### Critical

None that I could demonstrate. Two reachable cases (I-2, and the MMA union path in I-1) could be Critical if they fail
rather than merely run slowly; I could not execute either, so they are listed as Important with that caveat.

### Important

**I-1. On Ada-class and newer GPUs, decoding with a tail takes the "convert the whole cache to F16" path for the common
quantized/GQA case; the implementer expects a small overhead.**
`ggml/src/ggml-cuda/fattn.cu:1267` (`ggml_cuda_flash_attn_ext_tail`) uses the cheap two-run vector path only when the
existing selector, asked about the body alone, returns the vector kernel. The selector (`fattn.cu`, around line 812)
returns the vector kernel for 1-2 queries on cc >= Ada only when `gqa_ratio <= 4` or the pair is not natively supported by
the in-place MMA kernel; for q4_0/q4_0 or q8_0/q8_0 with head size 128/256 and a GQA ratio above 4 it returns the MMA kernel
(that is the point of the fork's in-place MMA). With a tail that choice sends the op to the union path
(`ggml_cuda_fattn_tail_build_union`, `fattn.cu:1203-1247`): per layer and per decoded token the entire quantized K and V
(`n_kv` rows) are converted to F16 into a pool buffer, the tail rows are appended, and the F16 MMA kernel reads
`n_kv + S` F16 rows. Batches of 3-8 queries (speculative verification) take the same path on Ada and newer for any GQA
ratio, because the selector sends them to MMA anyway.
Cost from the code: extra memory traffic per attention layer per step is about `2 * n_kv * H * (DK + DV) * 2` bytes
(write the F16 copy, read it back, instead of reading the 4.5-bit rows once). For 2 KV heads of width 256 at 64k that is
about 270 MB per layer per token; with 10 attention layers about 2.7 GB per token, i.e. several milliseconds per decoded
token on a card with ~1 TB/s, compared with a decode step of the order of 10 ms for a MoE of this class: plausibly +20-30 %
decode time at 64k, shrinking proportionally with depth (the cost is per `n_kv`, not per tail). The same bytes per prompt
ubatch are negligible (spread over hundreds of tokens). The report says the opposite ("expected decode overhead small,
prompt speed may drop"); the design note (section "How attention reads the mixed cache") rejects exactly this 8x-traffic
design for decode. Pascal (the only GPU run) always selects the vector kernel, so the tests could not show it.
Fix, in order of preference: (a) let the MMA body kernel emit partial results (parallel-blocks mode instead of stream-k;
`launch_fattn` already has `ggml_cuda_fattn_parts` for that and only asserts `!stream_k`) and keep the F16 tail pass plus
`flash_attn_combine_two`; (b) as an interim, route nb <= 8 to the two-run path with the vector kernel for the body even where
the selector prefers MMA (the vector kernel re-reads K/V once per query head, so at GQA 8 its traffic is about the same as
the conversion; it avoids the pool buffer and the conversion kernels but is not a cure); (c) at minimum, correct the
expectation in the report and design note and measure decode with the planned `llama-batched-bench` pair before merging.

**I-2. `--split-mode tensor` is not refused; tail tensors fall outside the split rules.**
`src/llama-context.cpp:577-598` refuses by cache type, FA and training only. In tensor split mode the KV tensors are placed
by `llama_meta_device_get_split_state` (`src/llama-model.cpp`, regexes `cache_(k|v)_l\d*`); the tail tensors are named
`cache_tail_k_l%d` / `cache_tail_v_l%d` (`llama-kv-cache.cpp:2672-2673`), match no pattern and default to mirrored, while
the K/V cache is split along the head axis. `handle_flash_attn_ext` (`ggml/src/ggml-backend-meta.cpp:854`) inspects only
sources 0-4, so each device would run FA over a head slice of K/V against a full-head tail. Failure scenario: `-sm tensor
--kv-tail 1024 -ctk q4_0 -ctv q4_0` on two devices: abort or wrong attention; either way not the clear start-up message the
design note promises for unsupported setups. I could not run this. Fix: refuse when `model.split_mode() ==
LLAMA_SPLIT_MODE_TENSOR` with a message (and add a case to the refusal test), or give the tail tensors the same split rule
and teach `handle_flash_attn_ext` about sources 6/7.

**I-3. The design note promises a log and a counter that do not exist; the rollback reserve is fixed at 64.**
`docs/development/kv-exact-tail.md:43-47` says a rollback deeper than R makes rows re-enter the window without a copy and
that "the cache counts such rows and logs them once per event (`kv tail: ... rows inside the window have no exact copy`)".
No such message or counter exists in `src/` (the only diagnostics are the slot-eviction warning at
`llama-kv-cache.cpp:2846` and the state-restore warning in `state_read_tail`). The test counts missing copies itself, from the
saved state. Consequence: after a regenerate/retry/branch that rolls back more than 64 positions (the server prompt-cache
case the note itself names), up to the whole window of the first queries is read quantized with no indication, for up to N
tokens; users measuring the quality benefit of `--kv-tail` would see a silent dip. R is `LLAMA_KV_TAIL_RESERVE`
(`llama-kv-cache.cpp:2589`), not an option, not in `--help`. Fix: implement the counter in the mask build (cells inside the
window of a query that have no slot and are not head rows) and log once per ubatch with a non-zero count at INFO or WARN
level, or delete the claim; consider making R an option (the memory cost is `R` rows per sequence) or defaulting it higher
(for example `max(64, N/8)`).

**I-4. Code paths that no test reaches.** The new tests are additions only (no existing test was touched or loosened), but:
- `tests/test-kv-tail.cpp:82` sets `kv_unified = true` for every context. The per-sequence-stream layout (`n_stream > 1`,
  the default for a server with several slots when `--kv-unified` is off) is never run: stream views `get_tail_k/v`,
  `s*tail_size` offsets in `set_input_tail_idxs`, the reshaped `cpy_tail_*`, `tail_streams[s1] = tail_streams[s0]` plus the
  deferred tensor copy in `update()` for cross-stream `seq_cp`, and the tail section of per-stream state. I read all of
  them and found no error, but nothing would catch one.
- qwen4exp (QSA) is tested with F16 K only (the indexer pool follows the K type), so the QSA graph mask with an exact K
  tail is never compared with the quantized K rows; the q8_0 QSA check has a window-one-longer contrast below its own
  tolerance (about 1.7x), so it constrains little.
- No test compares a batched prefill with token-by-token decoding under the same tail (the "per query, not per batch"
  property). Check (c) decodes single tokens; the prompt batches only feed the state.
- Slot recycling is exercised lightly: N = 8, M = 3, R = 64 and n_ctx = 256 give S = 256 = the whole cache, positions stay
  below about 110, so about 30 rows are ever released and reused. A long run past several multiples of S with S < n_ctx (cheap:
  n_ctx 1024, S 256, 600 tokens, check (c) at the end) is missing, as is a two-sequence run with both sequences far past their
  windows.
- `test-backend-ops` tail cases use `kv` of 512-768 and one `n_tail`: no case reaches the sparse gather (`K->ne[1] >= 4096`),
  the mask scan (`Q->ne[1] >= 1024`, `ne3 > 1` is covered), nb = 3-8, K quantized with V F16, or a tail wider than 256.
- The MMA union path (the default for prompt batches and, per I-1, for much of decode on newer GPUs) has not run on any
  hardware; the implementer says so.
- The eviction path for rows that share a position (M-RoPE images) is untested (stated by the implementer).

**I-5. State save/restore moves the tail one row at a time.** `llama-kv-cache.cpp:3545` (`io.write_tensor(t, slot*size_row,
size_row)`) and `:3629` (`io.read_tensor`) issue one backend transfer per row, per layer, per K/V. For N = 1024, M = 128 and
10-16 attention layers that is 25-40 thousand device transfers per save and per restore (hundreds of milliseconds to about a
second on a GPU), in the path the server uses for slot save and prompt cache. Slots are handed out in LIFO order, so rows
are not contiguous. Fix: copy the per-layer slot buffer of the stream once into host memory and index it, or sort the slots
and coalesce runs.

### Minor

- **M-1** `--kv-tail N` with `N >= n_ctx` makes the cache larger than an F16 cache (S is capped at the cache size, so quantized
  plus F16 of the same rows). `tail_enable` should warn or clamp. Test (f) deliberately covers this size.
- **M-2** A cache with K quantized and V F16 (or the reverse) is accepted (`any_quantized`, `llama-kv-cache.cpp:2620`) and
  stores a second F16 copy of the side that is already exact; BF16/F32 sides get an F16 copy that can differ from the body
  (rounding, range). Refuse the combination or document it.
- **M-3** CUDA pool sizing: `parts_*`/`meta_*` are allocated for the maximum block count `ceil(n_kv/DV)` per row
  (`fattn.cu:1273`: e.g. 33 MiB at 64k with 128 rows) although at most `parallel_blocks` are written; and
  `ggml_cuda_flash_attn_ext_get_alloc_size` returns only `ggml_nbytes(dst)` for the union path, so the `(n_kv + S)` F16 K and V
  buffers (about 130 MiB per layer call at 64k and H*D = 512) are not part of the reserved compute buffer. They come from the
  growing CUDA pool at the first long prompt, so a nearly full GPU fails at run time rather than at start-up.
- **M-4** CUDA tail support is checked on the V width only (64/128/256, `fattn.cu:1354`); other widths (for example 512) make
  `supports_op` false and the scheduler runs the op on the CPU with the cache on the GPU. Correct but very slow, with no
  start-up warning. Either log which layers fall back or refuse in `tail_check_reads`.
- **M-5** When flash attention auto-detection fails because a backend refuses the op with a tail, the thrown message is "needs
  flash attention, which is not available here"; it should name the cause.
- **M-6** `llama_context_params` gains two fields in the middle of the struct (after `type_v`); external bindings that
  mirror the struct need a rebuild. Appending would avoid that, if the fork cares.
- **M-7** On QSA models with a tail, the extended mask is built from a dense `[n_kv, n_tokens]` F16 exclusion input written on
  the host and uploaded every ubatch (about 64 MiB at n_kv = 64k and 512 tokens), plus a cast/cont/add/get_rows/concat chain
  per QSA layer. Not wrong, but it is new per-ubatch traffic that the mask-free QSA path did not have; worth including in the
  speed measurement.
- **M-8** InnerQ: the turbo quantizer can scale K per channel inside the CUDA `SET_ROWS` kernel (`TURBO_INNERQ` environment),
  and the exact K rows are not scaled. The graph passes a null scale for Q (`llama-graph.cpp:3296-3298`, "dynamic InnerQ is
  intentionally disabled"), so today the two are consistent, but a comment or assertion in `cpy_tail_k` would keep a future
  re-enable from breaking the tail silently.
- **M-9** Public content: two commit messages (`7e95fbbf9 tests: test-kv-tail criteria that hold for any fixture seed and any
  weight scale`, `348f473b0 ggml-cuda: the FA vector kernel reads mask rows by their stride, not by ne11`) name a specific consumer
  GPU model. The repository rule bans machine-specific details; a GPU model is borderline (it identifies a machine, it is not a
  name or driver version). "an sm_61 card" would do. The branch is already public, so this is a decision, not a blocker. The
  diff itself contains no drive letters, local paths, user or machine names, addresses or private-project names (grepped over the
  added lines and all commit messages); the design note's phrases "the owner's class of model" / "the owner's GPU" are generic.
- **M-10** Provenance: only the ggml op, llama and design-note commits credit the MIT-licensed project for the idea; the
  CUDA commit and the tests do not. That matches "idea only", and I found no sign of ported code (see below), so a one-line mention
  in the CUDA commit is a courtesy, not a requirement.

## KVarN section of the design note

- **Arithmetic is right**: `bits + 768*8/16384 = bits + 0.375`; the per-type bits per value (turbo 2.125/3.125/4.25, pq2_0m
  2.25) and the 64k table follow from the measured q4_0/q8_0 sizes (540/1020 MiB scaled by bits/4.5; 4.25/4.5*540 = 510, 4.375/4.5*540
  = 525, 3.125/4.5*540 = 375, 3.375/4.5*540 = 405).
- **The comparison with the turbo types is fair in structure** (token-wise ggml row types versus a 128x128 tile record that
  cannot be a ggml row type) and the reuse argument (the exact tail as KVarN's F16 staging; the two-source op reading "records +
  tail") is sound.
- **The work estimate looks low.** The note says 10-14 commits, 4,000-6,000 lines. The public KVarN implementation it compares
  with is, by line count, about 5k lines of cache/record code (cache class about 3.3k, record handling about 1.3k) and about 9k
  lines of CUDA (quantization/store about 3.2k, vector and MMA attention kernels about 5k) plus a 6.4k-line test file, before
  its Vulkan shaders. A version limited to the vector decode kernel, the F16-union prompt path and a CPU path (as planned) can
  be smaller, but 8-10k lines is a safer planning number than 4-6k, and the validation burden (two architectures) is as
  stated.
- **Missing from the decision rule and measurement plan:**
  1. The fork's quantized caches rotate q/k/v by default (`attn_rot`). State whether the published q4_0 numbers were measured
     with a comparable rotation; if not, add a row with `LLAMA_ATTN_ROT_DISABLE=1` or the comparison is against a weaker
     baseline than this fork has.
  2. Separate the contribution of the tail from the head: rows with `--kv-head 0` and with a head only are missing.
  3. On QSA models the indexer pool is quantized with the K type and the tail does not cover it; add a control with an unquantized
     indexer, or tail gains and losses from selection errors cannot be told apart.
  4. KLD on a wikitext chunk samples average behaviour and, at N = 1024, only 3-6 % of the keys of a scored query; the 7 % KLD
     difference between q4_0 + tail and kvarn4 + tail quoted from the public numbers needs an uncertainty estimate (paired
     per-token differences, same chunks) and one long-range task (retrieval at depth) before it drives a multi-week decision.
  5. Add the decode/prompt speed rows of the batched-bench pair and, per I-1, record the GQA ratio and GPU class with them.
  6. A citation and licence check for the quantiser itself (the note names the originating company but not the paper or the
     licence of the method) before any implementation starts; the MIT licence of the public implementation does not by itself
     settle that.

## Checked and found correct

Semantics and bookkeeping (read in full, `llama-kv-cache.cpp` unless noted):
- Rule and boundaries: a row is exact for a query at `p` iff `cell_head || p - pos < N` (`llama_kv_tail_row_exact`), i.e. the
  newest N positions including the query's own row; head rows are positions `< M` at write time. Release keeps rows with
  `pos_max - pos < N + R` per owning sequence, which covers every row any query of the current ubatch can need (the newest query
  is at most `n_ubatch` past the old maximum). No off-by-one found; the negative controls in the report (`<` to `<=`) are
  consistent with that reading and the tests do separate N from N + 1.
- No re-quantization happens: every row is written quantized and, in addition, exact; a row leaving the tail only loses its
  slot. So the hazard class "read before write / re-quantize from the wrong source" does not exist. A slot freed before a ubatch
  and reused by one of its rows is written by that ubatch's graph before the attention reads it, and no query of that ubatch
  needs the old row.
- `seq_rm` (end, middle, whole sequence), `seq_keep`, `clear`, rollback inside the tail: slots are released lazily by
  `tail_release` before the next `apply_ubatch`; a refilled cell either gets a fresh slot or rewrites its old one, never a stale
  exact row. Head flags are reset when a slot is freed and recomputed from the write position on every assignment.
- `seq_cp` in one stream shares the cell and slot and keeps it while inside any owner's window; cross-stream `seq_cp` copies the
  host tables immediately and the tensors in `update()` before any new write (same timing as the main cache).
- `seq_add`/`seq_div`: positions change in the cells, so the rule follows them; the K shift is applied to the F16 tail rows
  through a per-slot shift input built from the owning cell, in the same graph as the quantized rows, in the same (rotated) domain
  (`build_rope_shift` on `[ne0, S, n_stream]`; the node count budget is generic). Rows shifted below M do not become head rows,
  as documented. No cache defragmentation exists in this fork (grepped).
- Slot sizing: `S = pad256(n_seq_stream*(M + N + R) + n_ubatch)` capped at the padded cache size; the formula matches the code
  and the test (f) output I re-ran; the table in the note matches the formula (30/53/143 MiB).
- M-RoPE shared positions: `tail_assign` evicts the oldest non-ubatch row (head rows last) when the free list is empty; the
  `S >= n_ubatch` argument holds because rows of one ubatch never exceed `n_ubatch <= S`; the mask is built after assignment, so an
  evicted row is simply read quantized. The code is correct by reading, but untested (see I-4).
- Mask: exact cells move from their cell column to their slot column with their value (ALiBi bias preserved), every key is
  visible at most once per query; `block_uniform` rows use the first token's position consistently with the base mask; padding and
  stride use `dst->ne[0]` as the row stride everywhere in the CPU mask code. `GGML_ASSERT(n_tail_cols == 0 || !rows)` plus
  `fused_kv_rows = false` keeps the kv_rows path away.
- Slot columns for QSA: `build_tail_mask` (exclusion add, gather of the selection value per slot, concatenation) is consistent with
  the per-ubatch host inputs; `-inf + -inf` and masked gathers cannot produce NaN; the sparse bound `n_kv_max` stays valid because
  each selected cell is visible once.

Attention read path:
- CPU: the tail loop continues the same online softmax (max/sum/accumulator), converts Q to the F16 vec-dot type from the
  original float Q into a buffer that is large enough (the per-thread work area is `DK` floats), honours softcap, ALiBi slope
  and sinks (sinks applied once, after both sources), and the split-KV/tiled/AVX paths are bypassed by `has_tail`.
- CUDA vector path: tail mask is a view with the original row stride and a column offset that is a multiple of 256; the fix
  `maskh[j*(nb31/2)+i]` is correct for the old callers (their mask rows are exactly `ne11` long) and for the new ones; the only
  other mask reads in the vector kernel use `nb31`/`nb32`/`nb33` bases. The same mistake does not recur elsewhere on the tail
  paths: the KV_max scan and the sparse compaction take `nb[1]` and `K->ne[1]`, not the mask width, and the union path hands the
  whole mask (with `nb31`) to the F16 kernels. Meta/parts layout matches `flash_attn_combine_results`; fully masked halves give
  `exp(-FLT_MAX/2 - max) = 0` in `flash_attn_combine_two`, and sinks are counted once, in block 0 of the body run.
  `dst_meta == nullptr` as the condition for normalising reproduces the old `gridDim.y == 1` behaviour for every existing caller
  (the meta buffer is only allocated when `parallel_blocks > 1`).
- Union path layout: strides and offsets of the union descriptor, the per-stream contiguous conversion, the non-contiguous
  fallback and the tail copy kernel agree with each other and with `get_tail_k/v` (turbo head padding included).
- Turbo domain: exact rows go through the same pad + forward WHT (`ggml_turbo_wht`, groups of 128) as the dequantized rows' basis;
  Q is rotated once and the output un-rotated once. K and V are handled separately (K turbo with V q8_0 stores the exact V
  unrotated). Mean centering is subtracted from the exact K rows too. The k-sensitive test (all-exact turbo within 3e-4 of F16
  against 0.06-0.22 for plain turbo) confirms the domain on CPU; I re-ran it (below).
- The indexer pool is a separate `is_indexer` cache instance without a tail; its reads are counted on that instance and do not
  affect `tail_check_reads` for the attention cache. `get_kv_tail_cache()` of the hybrid and hybrid-idx memories returns the
  attention cache only (hybrid-idx derives from hybrid).

State: bit 8 of the `v_trans` word flags the section; the writer uses the member (not the flagged word) for the V loop; the
reader masks the bit before comparing, so an older binary sees an unsupported layout and fails, while a new binary loads old
states without copies, drops a tail section into a no-tail cache, and fails with a message on a layer-count or row-size/type
mismatch. Restored cells free stale slots first; running out of free slots degrades to quantized reads with a warning. Flags are
one byte per written cell and rows are read in the same order as written. Size computation by the counting writer matches.

Refusals (read): no flash attention (checked twice, including after FA auto-detection), training, F16/BF16/F32 K and V together,
caches sharing cells, indexer pools, sliding-window types, MLA (`layer.v == nullptr`), and every `llama_memory_i` that does not
override `get_kv_tail_cache()` (iSWA, hybrid-iSWA, DSA, MSA, DSV4, recurrent-only) with a message; any attention read that does
not pass the tail makes `tail_check_reads` fail after the reserve graphs (counted per `get_k`/`get_tail_k`). Drafts: MTP,
EAGLE3, DFlash, DSpark and the Gemma assistant arch are cleared in `llama_context`, and `common_speculative` clears it for the
draft it creates; a draft that reads the target through `ctx_other` reads quantized rows, which are complete. Exceptions: I-2
(tensor split) and M-2 (mixed exact/quantized sides) above.

Off by default (read, and the (b) check passes): with `kv_tail = 0` there are no tail buffers (`tail_bufs` is empty), no extra
graph inputs (`self_tail_*` stay null; `can_reuse_tail` is true), `get_tail_slots()` is 0 so mask widths are unchanged, `tail_release`
and `tail_assign` return immediately, the state word is unchanged, `kv_rows` is not disabled, and the CUDA/CPU code paths are
gated on `src[6] != nullptr`. The one change that reaches non-tail callers is the vector kernel's mask stride and its
normalisation condition, argued above to be equivalent for them; kernel selection and `get_alloc_size` are untouched.

Tests I ran (CPU-only, existing build folders, a few seconds): `test-fa-tail` OK (tail-masked equals plain FA, body-masked equals
the F16 path bit for bit, mixed masks 2.7e-7); `test-kv-tail` on the default fixture OK for the plain, hybrid and hybrid-idx models
((a) bit-identical to F16 at tail >= context for q8_0/q4_0, (b) bit-identical to the plain cache at N = 0, (c)/(e) agreement 4e-6 /
2e-7 against 5e-4 .. 7e-3 for a window one longer, (d) round trips, (f) formulas), and `--k-sensitive` OK (turbo all-exact
3e-4 against 0.06-0.22 plain; (c) 2e-3 / 6e-4 / 5e-5 against 3e-2 / 1e-2 / 7e-3). These match the report. The bit-identity of
(a) holds for non-turbo types with the attention rotation off, as the note says, and only for the CPU path. Test (c) builds its
reference from the context's own saved rows, so it proves the selection rule and the attention arithmetic, not independently
that the exact rows equal an F16 cache's rows; (a) and the turbo check cover that.

Licence/provenance: the public implementation the idea comes from has a different API (a separate tail mask and merge ops,
`--kv-tail-tokens`), different names and a different structure (descriptor routes, segmented tails); this branch uses one mask
with `n_kv + S` columns, `ggml_flash_attn_ext_add_tail`, `flash_attn_combine_two`. The combine kernel follows the fork's existing
`flash_attn_combine_results`, not that project. I saw no file that looks ported.

## Not checked

- Any GPU execution (none was allowed here). In particular: the MMA union path (prompt batches, and decode per I-1), sm_89 and
  newer code generation of the modified vector kernel, `flash_attn_combine_two` on real hardware, pool growth under memory
  pressure, CUDA graphs with the extra launches.
- `--split-mode tensor` and multi-GPU layer split with a tail (I-2 is from reading).
- The per-stream (`kv_unified = false`) layout at run time, cross-stream `seq_cp`, and server flows (slot save/restore through the
  server, prompt-cache reuse, speculative decoding with real rejections, context shift through the server); read only.
- Interplay of a draft context that shares cells with a tail target (`ctx_other`/shared `v_cells`): the target's slot tables
  are not updated by a draft's `apply_ubatch`; I found no path where the draft adds cells to the shared set, but did not trace
  every draft type.
- Metal, Vulkan, SYCL, HIP (the central check refuses the op there; not built or run).
- The full CPU test suite, the static build, and the whole `test-backend-ops` run; only the three commands above were repeated.
- Quality and memory on a real model at 64k, and any speed number; the formulas and tables were checked against the code, not
  against a measurement.
- BF16/F32 body behaviour beyond reading, and models with head sizes other than 64/128/256 on CUDA.

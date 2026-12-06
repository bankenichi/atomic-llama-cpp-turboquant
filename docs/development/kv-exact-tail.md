# KV cache exact tail (`--kv-tail`, `--kv-head`)

Written by an AI agent (Claude Opus 5.5) for the owner. Status: first version, implemented on
`feat/kv-exact-tail`. Part C (KVarN) at the end is a design and estimate only.

## Idea and provenance

A quantized KV cache loses most of its quality on the keys and values that attention weights most:
the newest tokens and the first few ("sink") tokens. BeeLlama.cpp (Anbeeld/beellama.cpp, MIT) keeps
the newest N tokens of a quantized cache exact in F16/BF16 next to the complete quantized cache and
reads both in one softmax ("KV cache precision tail"); its KVarN cache also keeps the first 128 tokens
exact. On a 27B model at 64k they report a median KLD against bf16 of 0.00185 for q4_0/q4_0, 0.00106
for q4_0/q4_0 plus a 1024-token tail, and 0.00091 for q8_0/q8_0, at 1,152, 1,248 and 2,176 MiB.

This fork takes the idea, not the code: BeeLlama's implementation (per-query descriptor routes,
compact rings with generations, SWA arenas, backend-specific merge kernels) is far larger than this
fork needs. Everything below was written for this fork's cache, graph and kernels.

## Semantics

Options, both off by default:

- `--kv-tail N` (`LLAMA_ARG_KV_TAIL`): the newest N positions of every sequence are read exact.
  0 = off (default). With N = 0 nothing below exists and the cache is exactly the plain quantized one.
  N at least the cache size is accepted (every row exact; the tests use it) but logs a warning: the
  slots are capped at the cache size, so the cache then holds a quantized and an F16 copy of every row,
  more than an F16 cache would.
- `--kv-head M` (`LLAMA_ARG_KV_HEAD`): the first M positions written to a sequence stay exact for as
  long as they exist. Only read when the tail is on; default 128; 0 disables the head.
- `--kv-tail-reserve R` (`LLAMA_ARG_KV_TAIL_RESERVE`): the rollback reserve, rows kept exact past the
  window (below). Default `max(64, N/8)`. Costs R F16 rows per sequence and attention layer, i.e.
  `R * 2 * (n_embd_k_gqa' + n_embd_v_gqa')` bytes per layer and sequence: on the owner's class of model
  about 30 KiB per row over all layers, so the default R = 128 at N = 1024 is about 4 MiB per sequence
  (it is part of the 1,792 slots of the example below).

Rule. For a query at position `p` and a key row at position `j` of the same sequence, the row is read
exact when an exact copy of it exists and either `p - j < N` or the row is a head row (written at a
position `< M`). Otherwise the quantized row is read. In normal forward decoding every row inside that
window has its exact copy, so this is exactly "the newest N and the first M positions are exact":

- **Per query, not per batch.** A prompt processed in batches of 512 and the same prompt decoded token by
  token see the same exact/quantized split for every query (unlike making a fixed set of cells exact
  for a whole ubatch). Batch size, speculative verification batches and draft acceptance therefore do
  not change which rows a query reads exact.
- **The quantized cache stays complete.** Every row is written quantized exactly as today; the exact
  copies are additional. Nothing is ever re-quantized, and a row leaving the tail costs nothing.
- **Sliding.** When a sequence grows, rows older than `N + R` positions behind its newest position lose
  their exact copy (`R` = rollback reserve, `--kv-tail-reserve`). The extra R rows mean that a rollback of
  up to R positions (rejected speculative drafts, `seq_rm` of the newest tokens) finds the rows that
  re-enter the window still exact.
- **Deeper rollback.** A rollback deeper than R (for example the server reusing a cached prompt that
  diverges more than R tokens before its end) makes rows re-enter the window whose copies were already
  dropped. They are read quantized until they leave the window again; new rows are exact as usual. The
  cache counts them for every ubatch (rows of the ubatch's sequences inside the window of one of its
  queries that have no copy), sums the counts, and logs a warning when such rows appear or grow in number
  (`kv tail: ... rows inside the window have no exact copy and are read quantized until they leave it`;
  while the same rows age out, the per-ubatch line is debug output). The counts are available through
  `llama_kv_tail_missed` (last ubatch) and `llama_kv_tail_missed_total` (sum) in `llama-ext.h`, and
  `llama_perf_context_print` prints the sum (`kv tail misses`). This is the only way the rule above is
  weaker than "always the newest N"; a larger R moves the point where it starts.
- **Context shift** (`seq_rm` of a middle range plus `seq_add` of the rest): the window moves with the
  positions, `p - j` is unchanged for the shifted tail, so its rows stay exact. Exact K rows get the same
  RoPE shift as the quantized rows. Head rows that are removed lose their copy; rows shifted down into
  positions `< M` do not become head rows (their exact data no longer exists). Turbo K caches cannot
  shift in place at all (unchanged: the server re-prefills).
- **Sequence removal** (`seq_rm`, `seq_keep`, `clear`): the copy of a row goes with the row.
- **Several sequences in a unified cache:** a row shared by several sequences (`seq_cp` in one stream)
  shares one copy; it is kept while it is inside the `N + R` window of any of its sequences.
  Cross-stream `seq_cp` copies the exact rows with the stream.
- **Rows sharing a position** (M-RoPE image tokens) can put more than `N + R` rows of a sequence inside
  the window, more than the slots are sized for. Then the oldest row outside the current batch (head
  rows last) gives up its slot and is read quantized from then on; the cache logs how many.
- **`seq_div`** (self-extend) moves positions non-uniformly. It is accepted; rows keep or lose copies by the
  rule above, rows that enter the window without a copy are read quantized and counted.
- **Speculative decoding:** the target context is covered by the above (verification batches are
  per-query, rejections are rollbacks within R). Draft and MTP contexts (`LLAMA_CONTEXT_TYPE_MTP`, DFlash,
  DSpark, EAGLE3 and Gemma assistant drafts) do not get a tail: the tail is a quality option of the
  model's own cache. A draft context created from the same parameters logs that it ignores
  `--kv-tail`. A draft that reads the target's cache through `ctx_other` (Gemma assistant) reads its
  quantized rows only.
- **Indexer pool** (hybrid-idx, DSA, MSA): the indexer keys are not attention keys and get no tail. On
  qwen4exp the QSA layers attend to the cells their indexer selects; the tail applies to the selected
  cells (a selected cell inside the window is read exact, an unselected one stays invisible).

## Storage

Per attention layer and stream, two F16 buffers of `S` rows ("slots"): `k_tail [n_embd_k_gqa', S]` and
`v_tail [n_embd_v_gqa', S]`, where `'` is the head size as stored in the main cache (turbo pads heads to
a multiple of 128). Host-side tables per stream: `cell -> slot`, `slot -> cell`, a head flag per cell,
and a free list.

```
S = pad256( n_seq_per_stream * (M + N + R) + n_ubatch )      R = --kv-tail-reserve, default max(64, N/8)
bytes = sum over attention layers of  n_stream * S * 2 * (n_embd_k_gqa' + n_embd_v_gqa')
```

`n_seq_per_stream` is `n_seq_max` for a unified cache and 1 otherwise. The `n_ubatch` term holds the rows
of the batch being processed: they need a slot before the rows they push out of the window can be
released. The padding to 256 lets `n_kv + S` keep the FlashAttention KV stride. Example: 1 sequence,
N = 1024, M = 128, R = 128 (the default for N = 1024), n_ubatch = 512: `S = pad256(1280 + 512) = 1792` rows. The cache logs the tail size at
start-up next to the KV buffer sizes, and it is part of the memory breakdown and the fit estimate.

Rows are written in the domain the attention reads: after the model's RoPE, the K mean-centering bias
and the attention rotation (`attn_rot`, a Hadamard on q/k/v for quantized caches), exactly the tensor
`cpy_k`/`cpy_v` writes. For a turbo K or V cache the exact row is additionally passed through the same
forward Walsh-Hadamard transform the turbo quantizer applies (`ggml_turbo_wht`, groups of 128), so an
exact row and a dequantized turbo row are in the same rotated basis: the query is rotated once and the
output un-rotated once, as today.

Slot bookkeeping is host-only and updated when a ubatch is applied to the cache (not while `prepare()`
simulates placements): first the slots of rows outside every window are released (positions as before
the ubatch), then each new row gets a slot (a cell that is reused keeps its slot) and its head flag.
A slot whose cell became empty is released lazily; a refilled cell always gets its exact row rewritten
in the same graph, so a stale slot can never be read for new content.

## How attention reads the mixed cache

Options considered:

1. *One kernel call over a view that is partly exact*: impossible without a new tensor type, since a
   ggml tensor has one type.
2. *Dequantize on the fly into F16 and attend with the F16 kernels*: no kernel work, but it converts the
   whole cache every step (at 64k, roughly 8x the memory traffic of a q4_0 decode), needs an F16
   temporary of the full cache per layer (hundreds of MiB of compute buffer at 64k, eating much of what
   the tail saves), changes the decode numerics of every row (the quantized vector kernels quantize Q to
   q8_1 and use integer dot products) and needs new dequantize-to-F16 copy kernels for the turbo types.
3. *Two sources in one softmax*: the quantized rows go through the existing quantized FlashAttention
   kernels, the exact rows through the existing F16 kernels, and the two partial results are merged with
   their running maxima and sums. Body rows keep exactly today's numerics.

This version uses 3, as one op: `GGML_OP_FLASH_ATTN_EXT` gets an optional second K/V source,
`ggml_flash_attn_ext_add_tail(fa, k_tail, v_tail)` (sources 6 and 7, F16). The mask has
`n_kv + S` columns: column `c < n_kv` is cell `c` of the quantized cache, column `n_kv + s` is slot `s`.
The softmax runs over both sets of columns. The host fills the mask so that every key is visible at most
once per query: a cell whose row is exact for that query is masked (`-inf`) in the quantized columns and
visible in its slot column; every other slot column is `-inf`.

- **CPU**: the reference loop (`one_chunk`) iterates over the quantized rows (Q converted to the body's
  vec-dot type, as today) and then over the exact rows (Q converted to F16, F16 dot products, as for an
  F16 cache), continuing the same online softmax. With the tail present the split-KV, tiled and AVX-512
  decode paths are not used; for a quantized body they were not used before either.
- **CUDA**: two passes, each with the kernel the existing selector picks for that pass alone, both
  leaving unnormalised partial results plus (max, sum) per row, which a small combine kernel
  (`flash_attn_combine_two`) merges into the output:
  - the *body pass* over the quantized rows, mask columns `[0, n_kv)`, with the sinks: exactly the plain
    op (the vector kernel with its quantized dot products, the tile kernel, or the MMA kernel that reads
    q4_0/q8_0 pairs in place), so the quantized rows keep today's kernels, numerics and memory traffic;
  - the *tail pass* over the S F16 rows, mask columns `[n_kv, n_kv + S)`, without sinks.

  The vector and tile kernels already have a "parallel blocks" output mode (unnormalised results per
  block plus (max, sum)); they now also write it with a single block when asked to. The MMA kernel works
  stream-k: with a tail it is launched with at least two CUDA blocks per output tile, so no block finishes
  a tile alone and every block leaves a partial result, and its fixup kernel merges the blocks of a tile
  into one unnormalised result per row instead of normalising it. Two blocks per tile need a pass longer
  than one KV block of the MMA kernel: the KV lengths of both passes are multiples of 256 and those blocks
  are at most 128 rows for the head sizes the tail takes (64/128/256) today; the supports check refuses a
  pass whose length does not exceed the largest KV block of its head size's MMA configurations, so a
  future configuration with 256-row blocks makes such a context refuse at start-up instead of aborting
  mid-decode. For the same reason a pass does not use the sparse gather when its per-query bound
  `n_kv_max` is 256 or less (no configuration has larger KV blocks).

  Everything the passes keep lives behind the op's output in the compute buffer, reserved at start-up like
  the other FlashAttention scratch, so the logged compute buffer is what the tail costs there:
  - the partial results: one entry per row for an MMA pass (the body's goes to the output itself), and for
    a vector or tile pass as many parallel blocks per row as the kernel wants within 8 MiB per pass. The
    region is padded to 16 MiB, so every batch small enough for the budget (decode, the 2-8 queries of
    speculative verification) reserves the same and none needs more than the reserved decode graph; prompt
    batches need `rows * DV * 4` bytes for the tail pass (rows = queries * Q heads; 16 MiB for a
    512-query ubatch with 32 heads of 256);
  - the stream-k scratch of an MMA pass (`ncols * (2 + DV/2)` float2 per CUDA block): sized so that two
    blocks per output tile fit for every column split the MMA kernel can choose, and more blocks, up to
    filling the GPU at the configuration's occupancy, for few queries; the kernel launch stays within it.
    The passes run one after the other and share it. For a 512-query ubatch with 32 heads of 256 at GQA 8
    it is `2 * 16384 * 130 * 8` bytes, about 33 MiB; for decode a few MiB.
  In batch-invariant mode (`GGML_CUDA_BATCH_INVARIANT`, which sends 1-8 queries to the vector kernel) the
  number of parallel blocks of a pass is bounded as for 8 queries whatever the batch size, so a query's
  partial results are split and merged alike when decoded alone and when verified in a batch. The MMA
  passes' stream-k split depends on the batch, as it does for the plain op.

  The first version of this branch handled prompt batches (and, on Ada and newer GPUs, every batch the
  selector sends to the MMA kernel: one or two queries with q4_0/q8_0 pairs at GQA above 4, any batch of
  3-8 queries) by converting the quantized rows into an F16 buffer with the tail rows appended and running
  one F16 kernel. That moves `4 * n_kv * H_kv * (DK + DV)` extra bytes per layer and call (write and read
  the F16 copy) and needs a pool buffer of `(n_kv + S)` F16 rows; for a decoded token at 64k with
  `H_kv * (DK + DV) = 1024` that is 256 MiB per layer, several milliseconds per token over a few dozen
  layers. The two passes instead add the tail rows (`S * H_kv * (DK + DV) * 2` bytes, 3.5 MiB at S = 1792)
  and the partial results (`4 * rows * DV * 4` bytes or less: written and read once per pass; 64 MiB for a
  512-query ubatch with 32 heads of 256, a few KiB for decode). For prompt batches the conversion would be
  cheaper only while `n_kv < 4 * rows * DV / (H_kv * (DK + DV))` (8k cells for that ubatch with 4 KV
  heads), where both costs are a fraction of a millisecond; beyond it the passes win, and they keep the
  in-place MMA kernel and need no pool buffer. So prompt batches take the passes as well.
- **Other backends** report the op with a tail as unsupported (one central check in
  `ggml_backend_dev_supports_op`). The context does not let that turn into a CPU fallback: if a
  FlashAttention op with a tail is scheduled on the CPU while its cache is in device memory (another
  backend, or on CUDA a head size other than 64/128/256 or K and V of different widths), the context is
  refused at start-up, naming the layer, the types, the head sizes and the batch. Whether a backend takes
  the op can depend on the number of queries (its kernel choice), so the graphs of a prompt ubatch and of
  1, 2, 3, 8, 16 and 64 queries per sequence (one sequence and all of them) are split at start-up, without
  allocating, and the scheduler's assignment of each tail op is read right after the split (a full
  reserve resets the assignments, and the split replaces the sources a backend copies in, so the cache's
  device is read from the cache). This holds for `-fa auto` as well: a quantized V cache, which a tail
  needs, turns flash attention on without the automatic check. With the cache in host memory
  (`--no-kv-offload`) the CPU runs it as intended.
- **Validated** GPU architectures: the vector and tile passes on Pascal (sm_61), all three kinds of pass
  (vector, tile, MMA with the stream-k partial results) on Blackwell consumer GPUs (sm_120). Volta,
  Turing, Ampere/Ada and AMD have their own MMA code paths (fragment layouts, meta writes of the stream-k
  blocks) and have not run the tail: the CI builds sm_61 and sm_120a only.

Two consequences worth knowing:

- With `N >= n_ctx` every key is read exact. On the CPU path a quantized cache uses, the result is
  bit-identical to an F16 cache when the attention rotation is off (`LLAMA_ATTN_ROT_DISABLE=1`; it
  rotates q/k/v for quantized caches only): the exact rows hold the values an F16 cache holds, are
  computed with the same F16 arithmetic and, for a fresh sequence, visited in cell order. A turbo cache
  stores its exact rows rotated, so there it equals an F16 cache up to rounding (measured 1e-5 against
  1e-3 for the plain turbo cache on the test models).
- With `N = 0` the op is never given a tail and nothing changes.
- Expected cost on CUDA: the body pass costs what the plain op costs; the tail pass reads S F16 rows
  (at 64k on q4_0 with S = 1792 about a tenth of the quantized rows' bytes) and adds two small kernels per
  layer (the tail pass's merge and the combine). Decode at 64k should therefore slow down by a few percent
  of the attention time, more at short context where S is not small against `n_kv`; prompt processing by
  less. Not measured yet: the `llama-batched-bench` pair in the GPU checklist measures it, and the GQA
  ratio and GPU class belong next to the numbers (they decide which kernel each pass gets).

For qwen4exp QSA layers the mask is computed in the graph from the indexer selection. With the tail on,
the graph builds the extended mask from that selection with two per-ubatch inputs of `S * n_tokens`
entries: an inclusion mask for the slot columns (0 where the slot is read exact by the query, `-inf`
elsewhere) and one index per (query, slot): the flat position of the slot's cell in the query's row of the
selection if the query reads it exact, else a padding element of its own after the selection. The graph
gathers each slot's selection value through these indices (`ggml_get_rows`), then writes `-inf` through
the same indices (`ggml_set_rows`), which drops the exact cells from the cell columns, and concatenates.
The first version uploaded a dense `[n_kv, n_tokens]` F16 exclusion mask instead: 64 MiB per ubatch at
n_kv = 64k and 512 tokens, now `2 * S * n_tokens * 4` bytes (7 MiB at S = 1792), plus one device-side copy
of the selection. The QSA sparse FlashAttention bound (`n_kv_max`) is unchanged: every selected cell is
still visible exactly once.

## State save and restore

The KV state of a stream gains a tail section after the V data: one flag byte per written cell
(has exact copy, head row) and, per layer, the exact K rows and then the exact V rows of the flagged
cells (F16, row size checked). Its presence is marked by bit 8 of the existing `v_trans` word, which an
older binary rejects as an incompatible V layout (a tail state is only written with flash attention,
where `v_trans` is 0) instead of misreading it. Loading:

- tail state into a tail cache: the restored rows get slots and their exact data;
- tail state into a cache without tail: the section is read and dropped;
- older state (no section) into a tail cache: the rows are restored without exact copies; rows inside
  the window are read quantized until they age out (logged once, counted as above).

The exact rows are written and read in cell order, but moved as runs of consecutive slots: one transfer
per run and layer, not one per row (the file reader and writer used for slot files transfer each call
separately). Slots are handed out lowest first, so the rows of a sequence sit in few runs: one or two
for a prompt and its continuation, about ten for 76 rows after 600 positions of sliding in ubatches of 16
(test-kv-tail with `KV_TAIL_TEST_VERBOSE=2` prints the counts). A restore takes the lowest free slots for
the restored rows, so they form one run in a fresh cache.

## Not supported in this version (refused at start-up with a message)

- `--kv-tail` without flash attention (the non-FA path has no second source).
- Sliding-window caches (iSWA, hybrid-iSWA), the DSA, MSA and DSV4 caches, caches that share cells with
  another cache, and MLA models (V is a view of K). `--kv-tail` with such a model fails with
  "--kv-tail is not supported for this model's cache".
- F16/BF16/F32 K and V together (nothing to make exact), and one side F16/BF16/F32 with the other
  quantized: the tail would keep a second copy of the side that is already exact (BF16/F32 rows rounded
  to F16). Both K and V must be quantized ("the K cache (f16) and the V cache (q4_0) must both be
  quantized"). The FlashAttention op itself takes any body types; the restriction is the cache's.
- `--split-mode tensor`: tensor parallelism splits the KV cache along the head axis, while the tail buffers
  and the tail sources of the FlashAttention op have no split rule ("--kv-tail is not supported with
  --split-mode tensor"). The layer and row split modes keep each layer's cache, and so its tail, on one
  device.
- Training contexts.
- `kv_rows` attention (`ggml_flash_attn_ext_rows`, the per-sequence cell lists of a unified cache) is
  switched off when the tail is on; attention then reads the whole unified cache with a dense mask, as
  with `LLAMA_KV_ROWS_DISABLE`.
- Chained MTP draft views: MTP contexts get no tail (see above).

## Tests

- `test-fa-tail`: the op on the CPU against two plain FlashAttention calls (all tail columns masked:
  equal to FA over the quantized rows; all quantized columns masked: equal to FA over the exact rows,
  bit for bit where the plain op takes the same CPU path, else within 2e-5) and against a
  double-precision reference for mixed masks, for q8_0, q4_0, turbo3 and turbo4 bodies, several heads,
  GQA and sinks, and the shapes of the CUDA cases below (1-8 queries and 64, head sizes 128/256, GQA
  1/4/8, causal masks with 1024 queries over 4096 + 1024 rows, sparse masks over 8192 + 4096 rows). It
  also emulates the CUDA merge on the host (stream-k blocks merged per tile, interleaved parallel
  blocks, the combine), which checks the arithmetic of the partial results, not the kernels.
- `test-backend-ops -o FLASH_ATTN_EXT -p n_tail`: cases with a tail, compared between the CPU and CUDA,
  chosen to reach every pass on Ada and newer GPUs: the vector kernel (1-2 queries, GQA <= 4), the
  in-place MMA kernel (1-2 queries at GQA 8 with q4_0/q8_0, 3-8 queries, prompt batches), the mask scan
  (1024 queries; 64 queries with two streams), the sparse gather (`n_kv_max` with head size 256 and GQA
  8), sinks and softcap on the MMA passes, tails of 256 to 4096 rows, head size 64 on the MMA passes
  (with 256-row passes of exactly two 128-row KV blocks), GQA 3, 5 and 6, and two streams with 8 and 64
  queries.
- `test-kv-tail` (synthetic llama, qwen35 hybrid and qwen4exp hybrid-idx models from their own fixture,
  `kv-tail-base-models`, with a fixed seed): (a) N >= n_ctx equals an F16 cache, (b) N = 0 equals the plain quantized
  cache, (c) logits for a prompt longer than N equal a reference that holds exactly the rows older than N
  quantized, built in the test from the context's own state, (d) state round trip with the tail and an
  old state without it, (e) context shift, sequence removal and a rollback inside the tail keep (c),
  (f) the reported tail size matches the formula (default and explicit reserve), (g) after a rollback
  within the reserve no row inside the window lacks its copy, after a deeper one the cache counts exactly
  the rows the reference state finds without a copy (and the logits still match the reference); the count is
  kept per sequence (a ubatch of another sequence in between does not drop it) and repeated deep rollbacks warn
  only when the running total has doubled, (h) per-sequence streams (`kv_unified` off): (c) per stream, after a cross-stream `seq_cp` and after a
  state round trip of one stream, (i) a prompt in ubatches gives each query the logits token-by-token
  decoding gives it, far below what the tail changes (the rule is per query), (j) 600 positions with
  S = 256 < n_ctx (the slots recycle more than twice) and two sequences far past their windows: (c), no
  row inside a window without its copy, and every exact row of the first attention layer equal bit for
  bit to an F16 cache's row of the same position (nothing before that layer attends, so its K and V do not
  depend on the cache type; this checks the slot contents themselves, which (c)'s reference takes over
  from the state), (k) on the M-RoPE model, 300 rows at one position exceed the slots: the oldest give up
  their copies, are counted, and the next tokens match the reference. On the hybrid-idx model every
  check uses a quantized K as well: the indexer pool takes the K type, and the reference converts the
  indexer keys to F16, which is exact for the fixture (its indexer selects every cell).
  The seed is fixed because the separation checks need a cache that matters to the logits: with fresh weights on
  every run (the shared `generate-models` fixture, as before) about one draw in five (12 of 60 seeds) left the
  QSA model's logits almost independent of its cache (a turbo3 cache moved them by 1e-6 to 6e-5 instead of 1e-4
  to 2e-3), a window one position longer then moved them by little more than the F32 rounding of the logits, and
  those checks failed at random (the tail agreed with its reference to about 2e-7 in every such run). The test now
  fails at once, with that reason, on weights where a turbo3 cache moves a model's logits by less than 1e-4;
  every seed above that passed (33 of 60), with at least 8.8x separation against the 5x required.
- `test-kv-tail-k` (`--k-sensitive`, the same models written with larger weights, where K changes the
  attention): an all-exact turbo cache equals F16 up to rounding (the exact K rows are in the rotated
  basis) and (c) separates from an off-by-one window.
- `test-kv-tail --gpu` (run by hand on a GPU machine): the layers on the GPU (all, or half of them with
  the rest and their cache on the CPU) against the CPU, with and without the tail, over a short script
  (prompt batches, single tokens, batches of 2, 3 and 8, a rollback inside the reserve, a state round
  trip) and a long one (5135 positions, tail 1024, head 128, ubatches of 1024). The tail path must agree
  across the backends as well as the plain cache does (`x <= 2y + 1e-5`). That alone cannot show that the
  GPU reads the tail where the tail's effect is below the device's noise against the CPU (an sm_120 GPU
  differs from the CPU by about 8e-4 with the fixture's weights, with and without the tail, more than a q8_0
  tail or the QSA model's tail changes), so a second check runs on the GPU alone, where the matrix products
  and every other op are the same on both sides: a tail over the whole context must be at least 4x closer to
  an F16 cache than the plain quantized cache is (`4e <= q`, all three on the GPU over the same script,
  short and long); a GPU that ignored the tail gives `e = q`. What stays in `e` is the attention kernels'
  own noise (two passes and a merge against one pass, F16 operands): on sm_120 6e-5 to 4e-4 with the
  fixture's weights, where a q8_0 cache or the QSA model's long run changes the logits only 1.7 to 3.3 times
  as much, and 4e-4 to 2e-3 with weights 0.4, where `q/e` is 7 to 501 for every type pair. The check is
  therefore enforced with `--k-sensitive` on the 0.4-weight models (`test-kv-tail --models <models-k>
  --gpu --k-sensitive`: every type pair, every model, short and long) and only printed on the fixture's
  weights. The state round trip must hold on the GPU, no
  batch may grow the compute buffers reserved at start-up, and no tail pass may take its stream-k scratch
  from the memory pool (the warning of that fallback fails the test). It also checks the start-up refusal on a head size the CUDA tail does not take (96): with
  `-fa on` and with `-fa auto` the context is refused ("would run on the CPU"), while the same model
  works without the tail.

## Expected memory at 64k on the owner's class of model

The quantized cache scales with the bits per value: at 64k this model's attention cache plus indexer
pool is 1,020 MiB at q8_0/q8_0 (8.5 bits per value) and 540 MiB at q4_0/q4_0 (4.5 bits), i.e. about
960 Mi values. The tail adds `S` F16 rows per attention layer, that is `S / 65536` of the F16 size of the
attention cache (at most `960 Mi * 2 B = 1,920 MiB`, less by the indexer share, which gets no tail):

| N (M = 128, n_ubatch 512) | S | tail at 64k, upper bound |
|---|---|---|
| 256  | 1024 | 30 MiB |
| 1024 | 1792 | 53 MiB |
| 4096 | 5376 | 158 MiB |

The server log prints the exact figure (`KV tail buffer size`, `exact tail: ... MiB`).

The compute buffer grows as well (see "How attention reads the mixed cache"): by the partial results and the
MMA passes' stream-k scratch of the largest FlashAttention op, about 16 + 33 MiB for a 512-query ubatch with
32 heads of 256 at GQA 8, and 16 MiB plus a few MiB for the decode graph; the logged `compute buffer size`
includes it. (Before this was reserved, the stream-k scratch came from the CUDA pool at run time, outside the
logged figures.)

## Part C: KVarN for this fork (design and estimate only, nothing implemented)

### What KVarN stores

KVarN (Huawei's calibration-free variance-normalised KV quantiser, as adapted in BeeLlama) works on tiles
of 128 tokens x 128 channels per KV head (heads of 256 or 512 are cut into 128-wide slices):

1. a per-head Walsh-Hadamard rotation of K after RoPE (and of V);
2. both-axis normalisation of the tile: about 16 Sinkhorn-style iterations alternate a scale per channel
   and a scale per token until the rows and columns have balanced variance (log-domain updates, clamped);
3. asymmetric uniform quantisation per row of the balanced tile at 2, 3, 4, 5, 6 or 8 bits: K rows are
   channels across the 128 tokens (per-channel quantisation, as in KIVI), V rows are tokens;
4. a record per tile: the packed payload (`128 * 128 * bits / 8` bytes), per row an F16 scale and an F16
   zero point (with the row normalisation folded in), and per column an F16 scale.

That is `bits + 768 * 8 / 16384 = bits + 0.375` bits per value: kvarn4 4.375, kvarn3 3.375. A tile can
only be quantised when its 128 tokens exist, so the newest incomplete tile stays in F16 (BeeLlama's
"intrinsic 128-token exact suffix"), and the first 128 tokens are kept exact as attention sinks.

### Against what the fork already has

| | turbo2/3/4 | pq2_0m (Prism) | KVarN |
|---|---|---|---|
| unit | one token, 128 channels | one token, 128 channels | 128 tokens x 128 channels |
| transform | per-token L2 norm, WHT with fixed signs | none (min and step per 128 values) | per-head Hadamard, Sinkhorn row/column balancing |
| quantiser | Lloyd-Max codebook (non-uniform, symmetric) | 2-bit affine per 128 values | uniform affine per row, 2-8 bits |
| written | token by token (`SET_ROWS`) | token by token | when a tile is complete |
| bits per value | 2.125 / 3.125 / 4.25 | 2.25 | bits + 0.375 |

The turbo types and pq2_0m are ggml types whose rows are tokens, so they fit the cache layout (one
row per cell), `SET_ROWS`, the FA kernels and state save/restore unchanged. KVarN's unit spans 128
cells, so it cannot be a ggml row type of the existing cache tensors: it needs its own cache storage
(records indexed by stream, head and tile, plus the F16 staging of the open tile), which is what
BeeLlama does with a separate cache class.

### What it could reuse here

- The exact tail of this note **is** the F16 staging KVarN needs: with `--kv-tail >= 128` the newest
  rows are exact anyway, so a KVarN body would only have to quantise tiles once they leave the tail;
  the head rows cover the sinks. The two-source FlashAttention op and its CUDA merge would read
  "records + tail" exactly as they read "quantized cache + tail".
- The turbo WHT kernels (`ggml_turbo_wht`) for the rotation (per-head instead of fixed 128-groups).
- The indexer handling: the QSA indexer pool stays q8_0/F16 as for turbo.
- Not reusable: the turbo block layout, `SET_ROWS` quantisation (a tile is quantised as a whole), the
  turbo FA kernels (per-channel K scales change the dot product: the channel scales fold into Q once
  per tile, the token scales multiply the logits).

### New kernels and code it needs

- a tile quantisation op (Sinkhorn balancing, affine quantisation, record packing): CPU and CUDA;
- FlashAttention over records: CUDA vector kernel for decode (fold the channel scales into Q per tile,
  integer or F16 dot products with the payload, token scales on the logits; V with per-token
  scale/zero point and per-channel scale); prompt processing can dequantise records into F16 scratch
  and run the F16 kernel as the body pass of this note's two-pass CUDA path; a CPU path;
- the cache class (record allocation per tile, the tile life cycle, sequence ops on partial tiles,
  rollback into a completed tile = re-staging it from the record, i.e. a lossy round trip unless the
  tail keeps those rows), state save/restore of records, K-shift (impossible in place, like turbo: the
  server re-prefills);
- tests: quantisation round trip against a reference implementation, `test-backend-ops` for the new
  ops on CPU and CUDA, model-level tests as for the tail.

### Memory at 64k on the hybrid memory

With the same 960 Mi values as above (attention cache plus indexer pool) and the indexer kept at q8_0:

| cache | bits per value | 64k, without tail |
|---|---|---|
| q8_0 | 8.5 | 1,020 MiB (measured) |
| q4_0 | 4.5 | 540 MiB (measured) |
| turbo4 | 4.25 | about 510 MiB + the indexer's q8_0 premium |
| kvarn4 | 4.375 | about 525 MiB + the indexer's q8_0 premium |
| turbo3 | 3.125 | about 375 MiB + the indexer's q8_0 premium |
| kvarn3 | 3.375 | about 405 MiB + the indexer's q8_0 premium |

plus the tail (table above), plus KVarN's own open-tile staging if it is not taken from the tail.

### Risks

- Quality is only known from BeeLlama's 27B dense measurements; the fork's hybrid MoE has a recurrent
  state and QSA sparse attention, where the per-channel K statistics of a tile may behave differently.
- Sinkhorn balancing per tile is iterative and costs prompt-processing time on every completed tile.
- Rollback into a completed tile and context shift need re-staging or re-prefill.
- A large, new kernel surface (CUDA vec + CPU, records in state files) that the owner's GPU has to
  validate, on sm_120a and sm_61.

### Size estimate

About 12-16 commits: cache storage class and tile life cycle (2-3), quantisation op CPU + CUDA (2-3),
FA over records CPU + CUDA vector + prefill conversion (3-4), state and sequence ops (1-2), CLI and
docs (1), tests (2-3), `test-backend-ops` for two new ops, a model-level test like `test-kv-tail`, and
GPU validation on both architectures.

Planning number: **8,000-10,000 lines** (the first version of this note said 4,000-6,000; an independent
review of this branch found that too low). The public KVarN implementation this note compares with
has, by line count, about 5,000 lines of cache and record code (the cache class about 3,300, record
handling about 1,300) and about 9,000 lines of CUDA (quantisation and store about 3,200, vector and MMA
attention kernels about 5,000), plus a 6,400-line test file, before its Vulkan shaders. A version
limited to the vector decode kernel, the F16 conversion for prompts and a CPU path, as planned here,
can be smaller, but not by half: the cache class, the record quantiser and the decode kernel are
needed in any version, and so is the validation on two GPU architectures. Several weeks of agent work
plus owner GPU time; considerably more than this tail.

### Measure turbo + tail first

At equal memory turbo4 (4.25 bits) sits just below kvarn4 (4.375), and turbo3 (3.125) below kvarn3
(3.375). Both turbo types already rotate (a fixed-sign WHT, which Gaussianises the channels much as a
per-head Hadamard does) and quantise with a Lloyd-Max codebook, which is closer to optimal than
uniform quantisation for Gaussian values. What KVarN adds is the cross-token normalisation (per-channel
K scales), which mainly helps with outlier channels in K. With the exact tail now available for both,
the measurement plan (report) runs turbo4/turbo3 with and without a 1024 tail first: if turbo4 + tail
reaches BeeLlama's kvarn4 + tail level on this model (their 27B figure: KLD 0.00099 at 1,232 MiB,
against 0.00106 for q4_0 + tail), KVarN is not worth its cost here; only if turbo3/turbo4 + tail stay
clearly worse than q4_0 + tail does KVarN become the next step.

Before those numbers drive a multi-week decision, the plan also needs:

1. **The rotation baseline.** This fork rotates q/k/v with a Hadamard for quantized caches by default
   (`attn_rot`). Check whether the published q4_0 figures had a comparable rotation; if not (or unknown),
   add q4_0 and q4_0 + tail rows with `LLAMA_ATTN_ROT_DISABLE=1`, or the comparison is against a weaker
   baseline than this fork has.
2. **Head and tail separately.** Rows with `--kv-head 0` (tail only) and with the head only (`--kv-tail 1`,
   which makes just the query's own row exact, with `--kv-head 128`), so the two parts' shares are known.
3. **An unquantized-indexer control** on QSA models: the indexer pool takes the K type (q8_0 under a
   turbo K) and gets no tail, so changes in the selection mix with the tail's effect. This fork derives
   the indexer type from the K type, so the control needs a small option first (for example an
   environment variable that keeps the indexer pool in F16); until then, note that the indexer is
   quantized in every quantized row.
4. **Uncertainty and one long-range task.** KLD over wikitext chunks samples average behaviour, and at
   N = 1024 only 3-6 % of the keys of a scored 32k query are exact. The 7 % KLD difference between
   q4_0 + tail and kvarn4 + tail quoted above needs an uncertainty estimate from paired per-token
   differences over the same chunks (for example a bootstrap over the per-token KLD values), and one
   long-range task (retrieval at depth, a passkey or a fact placed 16k-60k tokens back) for q4_0 + tail
   and turbo + tail.
5. **Speed.** Decode and prompt speed of every compared configuration (the `llama-batched-bench` pair of
   the GPU checklist), with the GQA ratio and the GPU class recorded next to them: they decide which
   kernel each pass of the tail gets on CUDA.
6. **Citation and licence of the quantiser.** The note names the company the method comes from, not the
   paper or the terms of the method itself; the MIT licence of the public implementation covers its
   code, not necessarily the method. Check both before any implementation starts.

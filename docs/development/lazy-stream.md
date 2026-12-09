# Streamed tables: `--lazy-mode stream` (2026-12)

Written by an AI agent (Claude Opus 5.5) on `feat/lazy-stream` from `main` `38601758f`. Purpose: run Qwen3.8-Flash-Next
(`qwen4exp`) on a machine whose RAM cannot hold both the host-placed experts and the n-gram embedding table, with the
experts resident and the table's rows read from the drive as they are needed.

## The problem

Flash-Next's n-gram embedding table (`per_layer_token_embd.weight`) is 320,001,536 rows of 160 values; the published
IQ3_XXS files keep it as IQ4_NL (90-byte rows, 28.8 GB) in a GGUF shard of its own. Each token looks up 16 rows (two
n-gram orders x eight hash heads), so a token touches 1.4 KB of the table.

Until now the table was memory-mapped, alone (`--lazy-mode auto`/`on`, the existing upstream mechanism) or with the
whole model (the default load). Every touched row brings its 4 KiB page into the process's working set, and the pages
accumulate. On a 64 GB machine that also holds about 35 GB of host-placed experts (`-ot ...=CPU`) the touched table
pages and the experts compete for the same memory, the OS evicts expert pages, and decode pays for paging them back.

## What `--lazy-mode stream` does

```
-lzm stream [--lazy-cache-mib N] [--lazy-stats N]
```

- **The table is never mapped or loaded.** The loader keeps its metadata only (`llama_model_loader::lazy_read::
  add_streamed`): no buffer type, no buffer, no mapping, and the mapping prefetch of the other weights excludes its
  range. The model opens a `llama_tensor_stream` (`src/llama-tensor-stream.{h,cpp}`) on the file that holds it.
- **Rows are read on demand** with explicit positioned reads: unbuffered where the platform allows it (Windows
  `FILE_FLAG_NO_BUFFERING`, Linux `O_DIRECT` with a probe and a buffered fallback, macOS `F_NOCACHE`), in whole aligned
  blocks (4 KiB, or the volume's sector size if larger), adjacent rows in one read (up to 1 MiB), issued by a pool of
  read threads (default 16; the environment variable `LLAMA_LAZY_STREAM_THREADS`, 1 to 64, overrides it). Each
  Windows worker has its own handle (synchronous I/O on one handle is serialized by the OS); POSIX workers share one
  descriptor through `pread`. A call wakes only the workers it has reads for. On Windows and Linux one block is read
  when the file is opened: a volume that accepts unbuffered access but refuses the reads falls back to buffered
  reads with a warning instead of failing at the first lookup.
- **A bounded LRU row cache** (`--lazy-cache-mib`, default 256 MiB per streamed tensor, bookkeeping included: about 64
  bytes per row on top of the row) keeps the hot rows; 0 disables it. With the 90-byte rows of the IQ4_NL table, 256
  MiB holds 1.74 million rows.
- **The rest is resident.** Without an explicit `--load-mode`, stream mode loads the other weights into memory instead
  of mapping them (load mode `none`). In a CUDA build the host-placed experts then land in pinned host buffers
  (`CUDA_Host`, page-locked: the OS cannot page them out; a failed pinned allocation falls back to pageable memory with
  the backend's warning). The decision is made before the tensors are created, because the buffer types depend on it.
  An explicit `--load-mode` is kept (`mmap` maps the other weights as before; the table is still streamed; `mlock`
  locks the loaded buffers). `mmap+mlock` locks each file's mapping up to its last loaded tensor, which takes in a
  streamed table that lies before other tensors of its file; the loader warns then.
- **Only models whose graph can stage the rows** stream (`streams_lazy_tensors()`, and the `TENSOR_READ_STREAM` create
  flag; today `qwen4exp` with its n-gram table). For any other model `--lazy-mode stream` is `--lazy-mode auto`, with a
  warning, including auto's handling of devices without mmap; the load mode is then not changed either.
- **What a streamed table is not part of:** `--check-tensors` does not validate it (warned), a `-ot` pattern does not
  place it (it has no buffer), the model's tensor list (`llama_model_size()`, quantize statistics) leaves it out, and a
  model with a streamed table cannot be saved (`llama_model_saver` asserts).

### Exactness

The graph gathers the rows of each ubatch from a **stage** (`llama_stream_stage`): a host tensor of the table's type
and row width with one row per lookup of the graph (16 x n_tokens rows; a 512-token ubatch's stage is 720 KiB). The
stage is allocated when the graph is built, from the same CPU device buffer type a lazily mapped table gets, and its
buffer is marked as weights. `set_input()` computes the global row of every lookup exactly as before, keeps each
distinct row once, has the stream copy those rows (the file's bytes, in the file's type) into the stage and rewrites
the lookups to stage rows. The graph is unchanged otherwise: `ggml_get_rows(stage, rows)` instead of
`ggml_get_rows(table, rows)`.

Because the scheduler places an op with a weight on the weight's backend (and asks the higher-priority backends
whether to offload it, which CUDA declines for `GET_ROWS`), the stage gives the gather the same placement as the
lazily mapped table, whose buffer type is the same CPU device type (`lazy_read::buft()`): on the CPU, by the same
kernel, on the same bytes. Each output row of `get_rows` is one row's dequantization and does not depend on the source
tensor's row count. The embeddings, and so everything after them, are bit-identical to the lazily mapped table, which
is what the default load does with the 28.8 GB table (`--lazy-mode auto` maps tables above 4 GiB lazily), on the CPU
and with the layers on a discrete GPU. A table that is not lazy (`--lazy-mode off`, or a small one under `auto`) takes
the input layer's buffer type, which can be the GPU's pinned host type; with a discrete CUDA GPU that is still a host
buffer gathered on the CPU (the test compares against it too), but an integrated device that accepts pinned host
buffers could place that gather differently. Setting the op-offload minimum batch to zero would make both placements
offload the gather.

### Logging

The stream logs its configuration when it opens, a summary when the model is freed, and with `--lazy-stats N` a line
every N seconds of use: lookups, cache hit rate (total and in the window), rows and bytes read, read operations, time
spent reading, MiB/s and reads/s while reading, cache fill. These are libllama info lines: the common tools show them
with `-lv 4` (`--verbose`). `llama_model_lazy_stream_stats()` returns the same counters to a program.

## Tests

`test-lazy-stream` (CTest, fixture `factored-models`, CPU; `--gpu` for the first GPU): the generated `qwen4exp-moe`
model rewritten twice, with the table moved to the end of the file (F32, its last row ends at the end of the file) and
with the table quantized to IQ4_NL (36-byte rows straddling the 4 KiB blocks) in a shard of its own; a 44-token prompt
in three ubatches and 10 decode steps (the decode graph must be reused, stage included). Against the default load
(everything mapped): the lazily mapped table, and the streamed table with the default cache, without a cache and 1
read thread, with a cache of one to four rows (eviction on nearly every lookup) and 16 threads, and with the other
weights mapped. Logits of every step and the `ple_embd` tensor of every ubatch are compared byte for byte; in each
streamed configuration two contexts then decode at once on the shared stream and must reproduce the logits; the read
statistics must show rows read, hits with a cache and none without, and the cache within its bound. A control
rewrites the table negated: logits and embeddings must change, so equality cannot be vacuous. A load without
allocations (the memory-fit pass) must stream the table without opening a stream and still reserve a context.

`test-tensor-stream` (CTest, CPU, the stream's source compiled in, ggml only): a 20.7 MB file of 230,001 known 90-byte
rows after a 777-byte header, the table ending at the end of the file. With 1 and 16 threads and with no cache, 12
rows and 64 MiB (435,771 rows, more than one 65,536-row chunk of the cache): random unsorted calls with repeats, a run
of 30,000 rows in reverse order (merged reads of at most 1 MiB), the last rows, a sweep over 90,001 rows and a re-read
of 70,000 of them (all from the cache with 64 MiB, none without), two threads at once; every row compared with its
expected bytes. Then the LRU order with a three-row cache, and the stage's remap (distinct rows once, lookups
rewritten). From a hard disk the test takes about 45 s (unbuffered random reads cost ~9 ms there).

Also checked by hand (CPU build): `llama-perplexity --kl-divergence-base` on the same model wrote byte-identical logit
files mapped and streamed (ubatch 128 with the cache, ubatch 32 without), KLD 0 and 100 % same top token.

### The reader on a real table

A local benchmark of `llama_tensor_stream` (no cache) on the published IQ4_NL table (28.8 GB shard), on the owner's
system NVMe SSD under Windows: all sampled rows equal buffered reads of the same bytes; unbuffered reads ran at
11,600-13,200 random 4 KiB reads per second (about 80 us each) with 1 to 64 read threads alike. A plain multi-threaded
unbuffered reader written for the comparison (one handle per thread, synchronous or overlapped, 1 to 32 threads) gave
the same 10,400-12,300 reads/s at every queue depth on that volume, also on the other shard. So the reads are
serialized below the stream, somewhere between the file system and the drive; an NVMe drive normally scales with
queue depth, and why this volume does not (an encryption or filter driver, power management) was not determined, nor
checked with a standard benchmark tool. On that volume extra read threads buy nothing: a decode step that misses all
16 rows costs about 1.3 ms, a cold 512-token ubatch (about 6,000-8,000 distinct rows) about 0.5-0.7 s. On a volume
that scales with queue depth the threads divide that time.

## Limits and open items

- **Validation on the real model** (the published IQ3_XXS files: KLD against a BF16 base reproduced to the last digit,
  decode speed and drive reads mapped against streamed) runs as a separate GPU job; its results belong in a later note.
- **No prefetch.** A decode step's rows depend on the token just sampled; a prompt's next ubatch could be read while
  the current one computes, but its n-gram windows reach into the cache cells the current ubatch writes. Not done.
- **Cache size.** 256 MiB is 0.55 % of the 28.8 GB table; a warm mapped table can grow into all free memory. Where
  memory is left beside the resident experts, a larger `--lazy-cache-mib` buys hit rate.
- The stage is allocated with every graph that is built (720 KiB for a 512-token ubatch; a reused graph keeps its
  stage); a per-context buffer of the largest size would avoid the allocations.
- `llama-bench -lzm stream` runs with the default cache (no option for its size or the statistics).
- `llama_model_params` gained `lazy_cache_size` and `lazy_stats_interval` at the end of the struct.

## Review

An independent review (Claude Sonnet 5.5, read-only, [`reviews/2026-12-lazy-stream--claude-sonnet-5.5.md`](reviews/2026-12-lazy-stream--claude-sonnet-5.5.md),
committed unedited) approved with should-fix items. Outcomes:

| Item | Outcome |
|---|---|
| S1 no read probe on the Windows unbuffered path | Fixed: one block is read through every handle at open; a refused read falls back to buffered reads with a warning |
| S2 stream mode turned mmap off for every model, without auto's no-mmap-device fallback | Fixed: `streams_lazy_tensors()` (qwen4exp with its n-gram table); any other model gets `auto`, load mode unchanged |
| S3 `mmap+mlock` silently locks the streamed table | Warned when a streamed range lies before another tensor of its file |
| S4 the reader's larger paths, the memory-fit pass and concurrent contexts untested | `test-tensor-stream` (above); `test-lazy-stream` gained the memory-fit load, two contexts at once and the graph-reuse check |
| M1 every call woke all helpers | One condition variable per helper; a call wakes the helpers it needs |
| M2 `LLAMA_LAZY_STREAM_THREADS` parsed with `atoi` | Parsed strictly, warned when out of range; documented above |
| M3 a later handle's failure fell back silently | The fallback warns for any handle (S1's path) |
| M4 check-tensors, `-ot`, tensor list | Documented above; `--check-tensors` warns |
| M5 saving a model with a streamed table | `llama_model_saver` asserts |
| M6 cli, completion, llama-bench READMEs | Updated; llama-bench has no cache-size option (listed above) |
| M7 fields inserted mid-struct | Moved to the end of `llama_model_params` |
| M8 "the limit is the volume" without a baseline | Reworded with the plain reader's numbers as the baseline and what was not determined |
| M9 stage allocated per graph build | Listed above, not changed |
| M10 a failing thread start terminates | The started helpers are joined and the error is rethrown |
| M11 "bit-identical" precise against which table | Reworded in the Exactness section |

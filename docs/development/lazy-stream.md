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
  read threads (default 16; `LLAMA_LAZY_STREAM_THREADS` overrides it). Each handle of a Windows worker is its own
  (synchronous I/O on one handle is serialized by the OS); POSIX workers share one descriptor through `pread`.
- **A bounded LRU row cache** (`--lazy-cache-mib`, default 256 MiB per streamed tensor, bookkeeping included: about 64
  bytes per row on top of the row) keeps the hot rows; 0 disables it. With the 90-byte rows of the IQ4_NL table, 256
  MiB holds 1.74 million rows.
- **The rest is resident.** Without an explicit `--load-mode`, stream mode loads the other weights into memory instead
  of mapping them (load mode `none`). In a CUDA build the host-placed experts then land in pinned host buffers
  (`CUDA_Host`, page-locked: the OS cannot page them out; a failed pinned allocation falls back to pageable memory with
  the backend's warning). An explicit `--load-mode` is kept (`mmap` maps the other weights as before; the table is still
  streamed; `mlock` locks the loaded buffers).
- **Only architectures whose graph can stage the rows** stream (the `TENSOR_READ_STREAM` create flag; today
  `qwen4exp`'s table). Other `TENSOR_READ_LAZY` tensors (gemma4, deepseek41, hy-v4-flash) are handled as with
  `--lazy-mode auto`, with a warning.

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
mapped table: on the CPU, by the same kernel, on the same bytes. Each output row of `get_rows` is one row's
dequantization and does not depend on the source tensor's row count. The embeddings, and so everything after them,
are bit-identical to the mapped path, on the CPU and with the layers on a GPU.

### Logging

The stream logs its configuration when it opens, a summary when the model is freed, and with `--lazy-stats N` a line
every N seconds of use: lookups, cache hit rate (total and in the window), rows and bytes read, read operations, time
spent reading, MiB/s and reads/s while reading, cache fill. These are libllama info lines: the common tools show them
with `-lv 4` (`--verbose`). `llama_model_lazy_stream_stats()` returns the same counters to a program.

## Tests

`test-lazy-stream` (CTest, fixture `factored-models`, CPU; `--gpu` for the first GPU): the generated `qwen4exp-moe`
model rewritten twice, with the table moved to the end of the file (F32, its last row ends at the end of the file) and
with the table quantized to IQ4_NL (36-byte rows straddling the 4 KiB blocks) in a shard of its own; a 44-token prompt
in three ubatches (graph and stage reused) and 10 decode steps. Against the default load (everything mapped): the
lazily mapped table, and the streamed table with the default cache, without a cache and 1 read thread, with a cache of
one to four rows (eviction on nearly every lookup) and 16 threads, and with the other weights mapped. Logits of every
step and the `ple_embd` tensor of every ubatch are compared byte for byte; the read statistics must show rows read,
hits with a cache and none without, and the cache within its bound. A control rewrites the table negated: logits and
embeddings must change, so equality cannot be vacuous.

Also checked by hand (CPU build): `llama-perplexity --kl-divergence-base` on the same model wrote byte-identical logit
files mapped and streamed (ubatch 128 with the cache, ubatch 32 without), KLD 0 and 100 % same top token.

### The reader on a real table

A local benchmark of `llama_tensor_stream` (no cache) on the published IQ4_NL table (28.8 GB shard), on the owner's
system NVMe SSD under Windows: all sampled rows equal buffered reads of the same bytes; unbuffered reads ran at
11,600-13,200 random 4 KiB reads per second (about 80 us each) with 1 to 64 read threads alike. A plain multi-threaded
unbuffered reader (one handle per thread, synchronous or overlapped) gave the same 10,400-12,300 reads/s at any queue
depth on that volume, so the limit there is the volume's random-read rate, not the stream: a decode step that misses
all 16 rows costs about 1.3 ms, a cold 512-token ubatch (about 6,000-8,000 distinct rows) about 0.5-0.7 s.

## Limits and open items

- **Validation on the real model** (the published IQ3_XXS files: KLD against a BF16 base reproduced to the last digit,
  decode speed and drive reads mapped against streamed) runs as a separate GPU job; its results belong in a later note.
- **No prefetch.** A decode step's rows depend on the token just sampled; a prompt's next ubatch could be read while
  the current one computes, but its n-gram windows reach into the cache cells the current ubatch writes. Not done.
- **Cache size.** 256 MiB is 0.55 % of the 28.8 GB table; a warm mapped table can grow into all free memory. Where
  memory is left beside the resident experts, a larger `--lazy-cache-mib` buys hit rate.
- `--load-mode mmap+mlock` with a single-file model: the lock grows over the file's ranges in order, so a table in the
  middle of the file would be locked (faulted in) with the tensors after it. Use `none`/`mlock`, or a split file.
- `llama_model_size()` leaves a streamed table out (it is not in memory).
- `llama_model_params` gained `lazy_cache_size` and `lazy_stats_interval` after `lazy_mode`.

# Review: 2026-12 streamed n-gram table (`--lazy-mode stream`, branch `feat/lazy-stream`)

Written by an AI: Claude Sonnet 5.5 (an AI model made by Anthropic), 2026-12-09. The code it reviews was written by an AI agent as well (Claude Opus 5.5). It is committed unedited. The review was read-only: git and file reading only, nothing was built or run. Statements about runtime behaviour are therefore read from the code and from the implementer's round note, and inferences are marked as such.

Reviewed: `git diff 38601758f..HEAD` (3 commits, 20 files, about 1,600 lines: `src/llama-tensor-stream.{h,cpp}`, `tests/test-lazy-stream.cpp`, the loader and model changes, the `qwen4exp` graph input, `include/llama.h`, `common/arg.cpp`, docs), against the implementer's round note `docs/development/lazy-stream.md`.

## Verdict

**Approve with should-fix.** I found no blocking defect: no wrong row, crash, deadlock, data race or lifetime error in the reader, the pool, the row cache, the stage or the loader changes, and the bit-identity argument holds structurally for the configurations the code produces (details under "Checked and found correct"). The should-fix items are: no read probe on the Windows unbuffered path (the Linux path has one), `-lzm stream` switching off mmap for every model even when nothing is streamed (and not applying the existing "auto" fallback for devices without mmap), a silent footgun with `mmap+mlock`, and test coverage that never reaches the reader's larger-scale paths. The minors are mostly documentation scope and small performance points. The public diff has no local paths, drive letters, user or machine names or hosts.

## Blocking

None.

## Should-fix

### S1. Windows opens unbuffered handles without ever probing a read; a refused read aborts the process at the first lookup

- Where: `src/llama-tensor-stream.cpp`, `stream_file::stream_file` (Windows branch, about lines 111-158) against the Linux branch (about lines 161-173, the "probe the first block" read); `llama_tensor_stream::impl::read_rows` (the `GGML_ABORT` at about line 565).
- Scenario: `ReOpenFile(..., FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS)` can succeed on a volume whose reads then fail with an alignment or "invalid parameter" error (inference: some network, virtual or filter-driver volumes behave like this; the Linux code's own comment says the same about O_DIRECT: "some file systems accept O_DIRECT at open but refuse the reads"). The Windows path has no equivalent probe, so the failure surfaces in the first `read_rows()` call, which is inside `set_input()` of the first decode, and ends in `GGML_ABORT`. The user gets a dead server after the model loaded successfully, where Linux would have logged a warning and fallen back to buffered reads.
- Fix: after opening the handles, read the first aligned block (or `alignment` bytes at offset 0) through `read_at`; on failure close, log the same warning as for the failed open, and reopen buffered. The same probe would also validate the `alignment` taken from `FileStorageInfo`.

### S2. `-lzm stream` clears mmap for every architecture, and the "auto" resolution for devices without mmap support is not applied to the tensors that are not streamed

- Where: `src/llama-model.cpp`, `llama_model_base::load_tensors`, the new block at about line 1947 (`ml.use_mmap = false` when `ml.lazy.mode == LLAMA_LAZY_MODE_STREAM` and the load mode is auto) and the existing block just after it (`if (ml.lazy.mode == LLAMA_LAZY_MODE_AUTO && !ml.use_mmap) { ... ml.lazy.mode = LLAMA_LAZY_MODE_OFF; }`); `src/llama-model-loader.cpp`, `lazy_read::add` (the new warning).
- Scenario 1: `llama-server -m <any non-qwen4exp model> -lzm stream` (for instance a plain dense model with no `TENSOR_READ_LAZY` tensor at all). The block runs before any tensor is created, so mmap is switched off and the whole model is read into RAM, although the stream feature does nothing for that model. The option help and the round note say only that the other weights are loaded "where the architecture supports it", which a reader takes to mean "only for a streamed table".
- Scenario 2 (read from the code, inference about the device): on a device whose `caps.mmap_support` is false (the case the existing block handles for AUTO, issues #28160 and #31943 as cited in the code), `-lzm stream` on a model with a lazy tensor over 4 GiB that is not streamed (gemma4, deepseek41, hy-v4-flash per the note) keeps `mode == STREAM`. `lazy_read::add` then returns true for the large tensor, so it is mapped, which is what AUTO was changed to avoid. The note and the option text both say these tensors are "handled as with auto".
- Fix: apply the AUTO resolution to STREAM for tensors that are not streamed (treat STREAM as AUTO inside `add()` after the `streams()` decision, or map it to AUTO when no tensor is streamable), and make the "load into memory" switch conditional on `!ml.lazy.streamed.empty()`, moving it after `load_arch_tensors()`. Check first that nothing in `create_tensor` reads `use_mmap` for a decision that must precede it (the override warning does read it; that one only wants the final value). If moving it is not wanted, say in the option help that stream mode disables mmap for the whole model.

### S3. `--load-mode mmap+mlock` with a streamed table silently reads and locks the table; only the round note says so

- Where: `src/llama-model-loader.cpp`, `load_all_data`, `lmlock->grow_to(weight->offs + n_size)` (about line 1993) for a single-file model whose table lies before other tensors; `docs/development/lazy-stream.md` "Limits and open items".
- Scenario: Flash-Next in one file with the table in the middle, `-lzm stream --load-mode mmap+mlock`: `grow_to` extends the lock to the end of each later tensor, so the 28.8 GB range of the streamed table is locked (and faulted in from disk) on the way. On the machine this feature targets (RAM that cannot hold both experts and table) this is the failure the feature exists to avoid, and the log gives no hint. The note documents it, but a user does not read the note when the command line is accepted.
- Fix: warn (or throw) in `load_tensors` when `use_mlock && ml.use_mmap && !ml.lazy.streamed.empty()` and a streamed range lies below the end of another tensor of the same file; or lock per tensor range instead of growing the lock. Stream mode with mlock and no mmap (`mlock` alone) is fine and should stay accepted.

### S4. The test never reaches the reader's larger-scale paths, the memory-fit pass, or concurrent contexts

- Where: `tests/test-lazy-stream.cpp` (whole file); the generated model's table is tiny (inference from the test's own comments: 36-byte IQ4_NL rows, a few thousand rows at most, so well under 1 MiB).
- What is missing, each read from the code:
  1. The 1 MiB cap on merged reads (`STREAM_MAX_READ`, the `hi - ops.back().off <= bounce_size` branch in `read_rows`) cannot trigger on a table smaller than the cap. The same holds for the cache's chunking (`row_cache::CHUNK_ROWS` is 65,536 rows, so the second chunk, `chunks.emplace_back` with the clamped size, and `data(s)` for `s >= CHUNK_ROWS` are never executed), and for a 16-thread pool with dozens of operations per call.
  2. The only EOF case is one table at the very end of an F32 file; the IQ4_NL case has its table at the start of its own shard and ends where the shard ends (also an EOF case, so that is covered), but a short read in the middle of a merged operation is not.
  3. The memory-fit pass (`no_alloc`: streams null, `stream_of` asserting) is claimed correct in the loader comments and in `llama_model::stream_of`, but no test loads with `no_alloc` and reserves a context.
  4. Two contexts sharing one stream (target plus MTP, or two server slots) are the reason `read_rows` is serialized by a mutex; nothing exercises it.
  5. There is no direct unit test of `llama_tensor_stream` against a reference (`pread` or a plain file read) with repeated, unsorted and adjacent rows, eviction order, `cache_size` small and large. The round note reports a manual benchmark of this on a real table, but nothing of it is in CTest.
  6. Graph reuse with the stage is said to be exercised ("graph and stage reused"), but no counter or log check shows that reuse actually happened in pass 0.
- Fix: add a stream-level test over a generated multi-MiB file (random rows, duplicates, rows straddling block and 1 MiB boundaries, the last row at EOF, more than 65,536 cache rows, 1 and 16 threads, cache of 0, a few rows and many), and a `no_alloc` load followed by a context reserve in stream mode; optionally a two-thread, two-context decode over one model. The model-level equality test is good and should stay.

## Minor

### M1. Every call with at least two read operations wakes all helpers

- Where: `llama_tensor_stream::impl::read_rows` (`cv_work.notify_all()`), `helper`.
- Scenario: the pool has up to 15 helpers; a decode step that misses a few rows uses `n_help = min(n_threads-1, ops-1)` of them, but `notify_all` wakes all 15, and those with `slot > n_active` go straight back to sleep. On a 16-lookup decode step this is up to 15 context switches per token for at most 15 useful wakes. Cost not measured (inference); small beside a 80 us read but not zero on every decode step.
- Fix: notify only `n_help` workers (per-slot condition variables or `notify_one` n_help times is not exact; a per-slot flag with its own variable is), or run small calls on the calling thread when `ops.size()` is below a threshold.

### M2. `LLAMA_LAZY_STREAM_THREADS` is parsed with `atoi` and is undocumented outside the note

- Where: `impl::impl` (`n_threads = atoi(env)`), `docs/development/lazy-stream.md`.
- Scenario: `LLAMA_LAZY_STREAM_THREADS=abc` or `=sixteen` gives 0, which is clamped to 1 thread without a message; values above 64 are clamped silently. There is no CLI option or entry in the option help.
- Fix: parse with `strtol`, warn on garbage, and log the resulting count (the info line already prints it, but at `-lv 4` only). Consider a `--lazy-threads` option instead of an environment variable.

### M3. A later `ReOpenFile` failure silently falls back to buffered reads

- Where: `stream_file::stream_file` (Windows), the `i == 0` condition around the warning.
- Scenario: if handle number 5 of 16 cannot be opened (handle or resource limit), `unbuffered` becomes false and the handles are reopened buffered, but the warning is printed only for `i == 0`. The user then runs through the OS cache, which is the behaviour the feature exists to avoid, with only an info-level line saying "buffered".
- Fix: log the warning for any `i`.

### M4. A streamed table bypasses `--check-tensors`, tensor overrides and the name table, and the docs do not say so

- Where: `llama_model_loader::create_tensor` (the early return in the stream branch), `llama_model_base::load_tensors` (`tensors_by_name` is built from `ml.ctx_map`).
- Read from the code: the table is in no context of `ctx_map`, so `check_tensors` validation (`ggml_validate_row_data` in `load_all_data`) never sees it, a `-ot` pattern that matches its name is ignored (`buft_for_tensor` is not called), and a name lookup through `tensors_by_name` does not find it. None of these is wrong for the stated use; each is a behaviour difference from the mapped table that a user of `--check-tensors` would expect to be told about.
- Fix: one sentence in the round note, and a debug or warn log when `check_tensors` is set with a streamed tensor.

### M5. `llama_model_saver` would write a streamed tensor from a null buffer

- Where: `src/llama-model-saver.cpp` `add_tensors_from_model` (`add_tensor(model->per_layer_tok_embd)`), `llama_model::streamed`.
- Scenario (inference, nothing in the diff calls it): saving a model that was loaded in stream mode passes a tensor with `data == nullptr` and no buffer to `gguf_add_tensor`.
- Fix: skip or assert on streamed tensors in the saver.

### M6. Other READMEs and the bench usage were not brought in line

- Where: `tools/cli/README.md` (line 58), `tools/completion/README.md` (line 141) still list `--lazy-mode` without `stream` and without the two new options; `tools/llama-bench/README.md` (line 72) still says `<on|auto|off>` although `llama-bench.cpp` prints `<on|auto|off|stream>`. Only `tools/server/README.md` was updated. `llama-bench` also has no way to set the cache size or the statistics interval, so a bench of `stream` always runs with the library default (256 MiB).
- Fix: regenerate or edit the three READMEs; consider `--lazy-cache-mib` for `llama-bench`.

### M7. `llama_model_params` gained two fields in the middle of the struct

- Where: `include/llama.h`, after `lazy_mode`.
- Scenario: any binding or program compiled against the old header and loading a new `libllama` reads every following field (`main_gpu`, `tensor_split`, `progress_callback`, ...) at the wrong offset. For a fork that ships its own tools this is acceptable, and the default-params function is updated in matching order, but it makes the merge from upstream (which has the same struct) a recurring conflict.
- Fix: none required; appending the two fields at the end of the struct would avoid both the ABI shift and the merge conflict.

### M8. The performance claim "the limit is the volume" has no raw-device control

- Where: `docs/development/lazy-stream.md`, "The reader on a real table".
- Read from the note: the stream and a plain multi-threaded reader both reach 10,400-13,200 random 4 KiB reads per second at every thread count and queue depth, which is one read per 80 us whatever the parallelism. That is the signature of serialized I/O somewhere (inference: a filter driver, encryption layer, the volume itself), not of an NVMe device, which usually scales with queue depth. The note concludes the limit is the volume's random-read rate without a baseline from a standard tool (for instance a queue-depth sweep with the platform's own benchmark) on the same volume. It matters because the design (16 threads, one handle each) is justified by parallel reads helping, and on this volume they do not (the note's own "about 1.3 ms for 16 missed rows" is 16 times 80 us, i.e. fully serial).
- Fix: add the baseline, or soften the sentence. If parallelism does not help on the target volume, a lower default thread count (and M1) would cost less.

### M9. The stage is allocated and freed with every graph build

- Where: `src/models/qwen4exp.cpp`, `build_inp_ple` (`ple_inp->stage->init(...)`), `llama_stream_stage::init`.
- Scenario: each graph that cannot be reused (a changed token count, the final short ubatch of a prompt, a server batch of a new size) allocates a context and a host buffer of `16 * n_tokens` rows (720 KiB for 512 tokens) and frees the old one. Cheap beside the model, but it is a malloc and a context per rebuild on the decode path; the memory-fit pass allocates them too.
- Fix: none needed; a per-context buffer of the maximum capacity viewed per graph would avoid it.

### M10. A failing thread start in the stream constructor ends in `std::terminate`

- Where: `impl::impl` (`helpers.emplace_back(...)`).
- Scenario: if the n-th thread cannot be created (`std::system_error`), `impl`'s destructor does not run (the constructor did not complete), so the already started, joinable helper threads are destroyed unjoined and the process terminates, instead of the load failing with a message. Very unlikely.
- Fix: catch, set `quit`, join, rethrow.

### M11. The "bit-identical to the mapped table" sentence in the docs is true against the lazily mapped table; against a non-lazy mapped table it depends on the buffer type

- Where: `docs/development/lazy-stream.md` "Exactness", `AGENTS.md`, `docs/development/performance-features.md`.
- Read from the code: a lazily mapped table is forced into the default CPU buffer type (`lazy_read::buft()`), which is what `llama_model::stage_buft()` returns, so the stage and the lazy table are placed by the same rule. A table that is not lazy (`--lazy-mode off`, or a table under 4 GiB with `auto`) takes its buffer type from `make_cpu_buft_list`, whose first entry is the first GPU device's pinned host buffer type when one exists. `ggml_backend_cuda_device_supports_buft` accepts that pinned type for an integrated device, so on such a device the gather on a non-lazy mapped table can be placed on the GPU while the stage's gather is on the CPU. The test's reference ("default load") shares the lazy path for large tables but not for the generated small one, and the `--lazy-mode on` row is the comparison that matches the claim. The same argument applies if `op_offload_min_batch_size` is set to a value at or below zero (`get_op_batch_size` returns 0 for `GET_ROWS`); then both placements would offload, with the mapped one copying the whole table.
- Fix: say "bit-identical to the lazily mapped table (`--lazy-mode on`/`auto` for the 28.8 GB table)" in the three places; the code and the test already do the right comparison.

## Checked and found correct

- **Pool synchronization.** `generation`, `n_active` and `n_running` are changed under `pool_mutex` and read by the helpers under the same lock; a helper not selected in one call keeps its old `seen` and wakes when a later generation includes it; the caller waits for `n_running == 0`, which counts every selected helper whether or not it found an operation; the destructor sets `quit` under the lock and joins. `ops`, `misses`, `cur_dst` and `err` are published to the helpers by that mutex and read back after the wait, so there is no race. Distinct operations write distinct bounce buffers (`bounce[slot]`) and distinct destination rows (`misses[m].dst` is unique even for repeated rows).
- **Operation building.** Misses are sorted by row, so spans are monotone; merging requires adjacency or overlap and a merged span within `bounce_size`; a fresh span is at most `align_up(row_size) + alignment`, within `bounce_size`; every row's bytes lie in `[o.off, o.off + len)`. The `pos + row_size > o.off + got` test turns a short read (EOF) into a clear error instead of stale bytes.
- **Unbuffered reads.** Offsets, lengths and buffers are multiples of the alignment (4096 or the volume's larger power of two up to 64 KiB); a short read at EOF is accepted and the check above covers the row; Linux `read_at` stops on a short read that is not a block multiple (the next offset would be unaligned) and on 0; EINTR is retried; Windows uses one `OVERLAPPED` per read on a synchronous handle and treats `ERROR_HANDLE_EOF` as end of file.
- **Row cache.** The LRU list (`prev`/`next`/`head`/`tail`) is consistent on find, insert and eviction; duplicates in one call are inserted once; chunk sizes are clamped to the capacity; `slot_of.reserve` is bounded; the capacity is derived with the 64-byte bookkeeping charge (256 MiB gives 1,743,087 rows of 90 bytes, matching the note). The cache is only touched under `mutex`, with hits copied before the reads and inserts after them.
- **Stage.** `gather` sorts indices by row, keeps each distinct row once, rewrites the lookup rows in place, and reads `uniq.size() <= n <= capacity` rows into the stage; only rows that the graph indexes are ever read by `ggml_get_rows`. The stage is created per graph result and lives as long as that result; `can_reuse` compares `rows->ne[0]` with `n_heads * n_tokens`, which is also the stage's capacity, so a reused graph keeps a stage of the right size.
- **Placement.** Read from `ggml_backend_sched_backend_id_from_cur` and `ggml_backend_sched_backend_from_buffer`: an op with a source in a weights-marked buffer goes to the first backend that supports that buffer type and the op; the offload branch applies only to a host buffer assigned to the last (CPU) backend, and CUDA's `offload_op` returns a batch size of 0 for `GET_ROWS` (below `op_offload_min_batch_size`). The stage (default CPU buffer type, usage set to weights) and the lazily mapped table (mapped buffer from the same CPU device) are both host buffers of the CPU device with no backend-specific buffer-type test in CUDA or Metal that distinguishes them, so the gather lands on the same backend and runs the same kernel on the same bytes. See M11 for the one family of configurations where the reference is a different kind of table.
- **Loader.** The streamed branch comes after `check_tensor_dims`, handles `TENSOR_ALLOW_RESHAPE` through `t_meta`, excludes duplicated tensors and models without files, makes the same decision with and without allocations (so the memory-fit pass builds the same graphs), counts `n_created`, and removes the bytes from `size_data` before `init_mappings` adds the whole weights map (the same pattern as the skipped-tensor path just above it), so progress reaches 1.0. The moved `lazy.add` call sees the same arguments as before. `for_file` now returns a merged copy by value and its single caller binds it to a `const &` parameter; the mapping prefetch (`MAP_POPULATE`, `POSIX_MADV_WILLNEED`, the Windows prefetch) skips the streamed ranges.
- **Ownership and lifetimes.** The metadata context moves from the loader to the model (`pimpl->ctx_streamed`) before the loader dies; the tensor pointers stay valid; `streamed` is keyed by tensor pointer; a model loaded without allocations holds null streams, `llama_model_lazy_stream_stats` skips them and `stream_of` asserts with a clear message. The stream joins its helpers before logging the summary and before the file closes. Split files: the shard index comes from the weight record and `files.at(idx)->path()` is that shard's own path; the `(file*)` case is rejected with a message.
- **Portability (read, not compiled).** Linux: `O_DIRECT` is guarded by `#if defined(O_DIRECT)` and `__linux__`, `posix_memalign`, `pread`, `posix_fadvise` (guarded by `POSIX_FADV_RANDOM`) come from headers that are included; macOS: no `posix_fadvise`, `F_NOCACHE` guarded, no alignment requirement violated; MSVC: `_aligned_malloc`, `ReOpenFile`, `GetFileInformationByHandleEx` (guarded by `NTDDI_VERSION`), `std::max<size_t>({...})`, `ggml_fopen` for UTF-8 paths. `GGML_UNUSED` covers the parameters that are unused on one platform; I saw no unused-variable or unused-function warning. The `format(...).c_str()` temporary in the info line lives to the end of the full expression.
- **Logging.** The library's info lines map to the trace verbosity in `common_log_get_verbosity`, so "visible with `-lv 4`" in the docs is correct; the unbuffered-open fallback is a warning and always visible.
- **Docs against the code.** Thread default of 16 and the environment override, 1 MiB and 4 KiB-or-sector sizes, one handle per Windows slot and a shared descriptor on POSIX, the 64-byte bookkeeping, the 256 MiB default in both the library and common defaults, the 720 KiB stage for 512 tokens, the explicit-load-mode exceptions, the mmap+mlock limitation, `llama_model_size()` leaving the table out, and the two new `llama_model_params` fields all match the code.
- **Test logic.** The comparison is not vacuous: the negated-table control proves that logits and the captured `ple_embd` depend on the table; the capture count is checked (3 ubatches plus 10 steps); the byte-wise `memcmp` covers every output row; the statistics checks (hits plus misses equal lookups, no hits and zero capacity without a cache, hits with the default cache, a one-to-seven-row capacity for the 400-byte cache given the generated row sizes of 36 and 256 bytes) are consistent with the code's capacity formula. `_putenv_s(name, "")` removes the variable on Windows, so the unset case is real.

# Review: Basalt port round 1 (fork feat/basalt-port c45cec705..d387c72d9, research scripts 273b3d7)

Copied from the owner's private research repository, where it is kept unedited. Here the private repository's name and 3 local paths are replaced; nothing else is changed. Part B of the review covers the private scripts (converter, harness, job writer); they are not in this repository.

Reviewer: Claude Sonnet 5.5 (AI), 2026-12-13

Review only. Nothing was edited or run on a GPU. I read the diffs and the surrounding code, and checked the earlier fork_bench results on the local disk. Severity: bug = wrong result or failure on a normal path; risk = wrong or unsafe under a plausible condition; nit = minor.

## Findings

### 1. bug: job 4 asks for a 64k prefill that cannot fit in `-c 65536`
`scripts/basalt/swift_port_jobs.py:94`, and the variants at lines 99-102.

`fork_bench.py` builds the 64k prompt as `before_body + 4 random ids + 65,536 body ids + after`. That is more than the 65,536 context of `-c 65536`.

Evidence: the earlier run's `fork_bench.json` has `prefill_64k_tps = None` with `HTTPError 400: 'Bad Request'` for all three variants, run with the same `-c 65536`. The new job repeats the setup, so the 64k prefill fails on every variant. Decode and 16k still record, so the job looks successful, but the 64k column is empty.

Fix: use `-c 66000` or more for job 4 (adjust `--bench-cache-mib` for the extra KV). Alternatively make `fork_bench.py` cut the body to `ctx - len(before) - len(after) - 8`. Then compare against Basalt's number at that same depth.

### 2. bug: `save_profile` checks the stream before it is closed, so a failed flush can replace a good learned file with a truncated one
`src/llama-moe-cache.cpp:1329`.

`if (!f)` runs inside the scope, before the `ofstream` destructor flushes and closes the file. A disk-full or I/O error at flush is not seen. The code then renames the `.tmp` file over the good profile.

Scenario: the disk fills during the write. The learned file now has a bad size. The next start throws "truncated or too long", because a malformed profile stops the load, so the model does not start until the file is deleted.

Fix: call `f.flush()` and `f.close()`, then check `f.fail()`. Delete the tmp file on any failure. Consider treating a malformed learned (LMCP) file at load as a warning with a cold start. The user's own save output is not hostile input, and a refusal to load costs more than a cold start.

### 3. risk: the slow-run guard will probably abort the `nodraft` launch and distort the `tier_cold` launch
`scripts/basalt/swift_serve.py`, lines 57 and 67-68. The guard is in `q4_serve.one_launch`/`slow_check`, with `--slow-frac 0.5`.

The baseline is the `base` launch with MTP, n_max 3, acceptance about 0.67. That gives about 2.4 tokens per step. `nodraft` is therefore expected at roughly 0.4-0.5 of the baseline, which is what 3 consecutive requests below 50 % trips on. The launch exists to measure that floor.

`tier_cold` goes straight to `cat8` on an empty cache. The first 3 requests of 128 tokens each are the cold phase, and the launch exists to measure it. They can fall below 50 % of a baseline taken with a warm cache.

Fix: give each launch its own guard fraction. Use for example 0.25 for `nodraft`, and off or 0.25 for the `tier_*` launches. Keep 0.5 elsewhere.

### 4. risk: the MTP draft head rows in the main GGUF are never verified; the status doc overstates this
`scripts/basalt/basalt_to_gguf.py:719-721` and `docs/research/basalt-port-2026-12.md`.

`Sections.build("mtp/draft_vocab")` returns only `draft_head_ids.weight`. The `draft_head.weight` rows and `draft_head.scale` are not compared against `codes[ids]` and `scales[ids]`. Only the DFlash2 copy has a row check (`verify_dflash2_draft_vocab`), and only when `dflash2` is among the parts.

With `--parts main --draft-head --verify` the output says "every section MATCHES" while the head rows are unchecked. The doc says the draft vocabulary "head rows and scales matches in both the MTP head and DFlash2's d2t and output". For the MTP head that is not what the code checks. The only evidence is the equal CPU acceptance, which is weaker.

Also, `want` adds `mtp/draft_vocab` only if `--draft-head` is passed at verify time. A verify run without the flag silently skips it.

Fix: add a `verify_main_draft_head` that compares `draft_head.weight` and `.scale` with `codes[ids]` and `scales[ids]`, and detect the tensor in the GGUF instead of relying on the flag. Then correct the doc.

### 5. risk: `draft_head_ids` values are not range-checked, and the CUDA `set_rows` does not check them
`src/models/qwen4exp.cpp:344` and the scatter at about line 714.

The loader checks only the type (I32). An id at or above `n_voc` or below 0 gives, on CPU, a `GGML_ASSERT` at `ggml-cpu/ops.cpp:5721`. On CUDA, `set-rows.cu` uses `dst_row` with no bounds check, so it is an out-of-bounds device write. The converter does check this (`draft_vocab()`), so only a hand-made or corrupt GGUF triggers it.

Fix: after loading, validate min and max of the ids once (the tensor is on the host or can be read) against `n_vocab`, and refuse the file. The same applies to the existing qwen35 path.

### 6. risk: hostile profile files can cause a huge allocation or NaN shares
`src/llama-moe-profile.cpp:45, 81, 94, 60`.

- **STRP allocation.** `seen(n_all)` is allocated before `n` is tied to the file size. A 24-byte STRP file with `nl = 0xFFFFFFFF`, `ne = 256`, `n = 0` asks for 2^40 bytes. That is `bad_alloc` at best, and an OOM kill on an overcommitting Linux at worst. The Basalt path is safe because `n == n_all` and the size equality are checked first. Fix: require `nl <= 65536` (layers are u16) for both ranking formats and for LMCP, and check it before any allocation.
- **LMCP weight.** `!(w >= 0.0)` accepts `+inf`. The next merge computes `0*inf = NaN`, writes NaN shares, and the next load refuses the file. Fix: require `std::isfinite(w)`, and clamp to `LLAMA_MOE_PROFILE_MAX_WEIGHT` at load.
- **32-bit builds.** `(size_t) nl*ne*sizeof(float)` can overflow on a 32-bit size_t. This is theoretical; the fork targets 64-bit.

### 7. risk: the learned share and the steady CRF mix two meanings of "p"
`src/llama-moe-cache.cpp:261-265` (counting) and `:112-120` (`steady_crf`/`place`).

- `n_picked[key]++` counts one per lookup, over the union of the ubatch's experts. `n_plans` counts one per lookup, whatever the token count (up to 32).
- `steady_crf` uses `p/(1 - 2^(-1/128))`, which is right only if one lookup is one token. With a lookup of T tokens the clock advances T per lookup, so the real steady CRF is `p/(1 - 2^(-T/128))`. For T = 4 (MTP drafts of 3) the warm CRF is about 4x too high.
- The union makes p larger than the per-token share. A lookup of 17-32 tokens (the tail chunk of a prompt) selects close to all 256 experts. The BOS/EOS warm-up decode of `common_init_from_params` also counts as a lookup.
- The ranking path assumes a per-token mean of `n_used/n_expert`, so the two sources are inconsistent when merged.

Effect: an overestimated CRF puts entries in a higher class (`age/2^class`), so unused profile entries are evicted more slowly than the docs imply. The saved profile is skewed toward batched traffic.

Fix: count per token. Increment `n_picked[e]` for every occurrence in `ids` and `n_plans` by `n_tokens`. That gives a per-token share, which matches the ranking semantics and `steady_crf`. Optionally skip lookups of more than 8 tokens, as the warm-up statistic does.

### 8. risk: the prefill launches `ub1024/2048/4096` keep the cache sized from the `ub 512` probe
`scripts/basalt/swift_serve.py:60-62, 249-250`.

The cache is `budget - probe - 300`, with the probe taken at `ub 512`. The compute buffer grows with `ub`, so these launches can exceed the budget and spill into shared memory on WDDM. The earlier real job shows the need: `jobs_forkbench_10ead5d.json` cut `--moe-cache-mib` from 9000 to 7500 and 6000 for ub 2048 and 4096.

Fix: size the cache per launch from the reserved compute buffer (read it from a probe log at that `ub`), or subtract a fixed allowance per `ub`. Record `peak_proc_mib` against the budget and flag overshoot.

### 9. risk: prefill reads in hotness order, random on disk, and bypasses the direct-I/O reader
`src/llama-moe-cache.cpp:1255-1290`.

Experts are uploaded one `ggml_backend_tensor_set` per expert per tensor, in profile-rank order, straight from `w->data`. With mmap'd experts that are not in the page cache, this is random 1 MB reads, about 21k for an 8 GB cache. On a hard disk that takes minutes, not "a few seconds". When the model is more than 1.2x RAM the existing path uses `reader` (direct I/O), but prefill ignores it. The doc does qualify "when they are in the page cache".

Fix: place experts in rank order (needed for the list order), but defer the uploads. Sort them by `(ip, il, e)`, merge adjacent experts and consecutive slots as `copy()` does, and send them through `reader` when it exists.

### 10. risk: the harness does not assert the learn-then-learned chain
`scripts/basalt/swift_serve.py:208-210, 268-272`.

- If `tier_learn` exits ungracefully (`rec["exit"] == "killed after 120 s"`) or is slow-aborted, `learned.lmcp` is not written. `tier_learned` then logs "not found, the cache starts empty". It runs and records `warmup_start: cold start`, but nothing fails.
- If the probe errors, `raise SystemExit` happens before `rec["launches"].append(r)` and `save()`. The probe's failure record never reaches `swift_serve.json`.
- `cache = budget - probe - 300` can be negative; there is no check.
- `--cache-mib` also overrides the probe's `cache=0`.

Fix: after `tier_learn`, fail the launch if the file is missing. After `tier_learned`, fail if `warmstart_experts` is absent. Save the probe record before exiting. Clamp or abort when the cache is below a minimum. Exempt the probe from `--cache-mib`.

### 11. nit: a profile for a different layer count is accepted silently
`src/llama-moe-profile.cpp:45-66` and `:81-85`.

Only the expert count is checked. A profile with the same `n_expert` but another layer count or layer mapping loads, and the layers line up wrongly. The result is a poor warm start, not a failure. `common_expert_profile_check` already enforces layers for the STRP reader.

Fix: log a warning when the file's layer count differs from the model's MoE layer count. Count the nextn layer separately.

### 12. nit: using the same path for load and save overwrites a Basalt or Strata ranking
`src/llama-moe-cache.cpp:1301-1340` and `docs/moe-cache.md`.

The doc says to "give both arguments the same file". If the first file is Basalt's shipped `.prof`, the first exit replaces it with an LMCP file. Two processes saving to the same file lose updates (last writer wins). Fix: refuse or warn when the loaded file is a ranking and the save path equals it. Mention it in the doc.

### 13. nit: the layer-order detection can reject a genuine very short STRP ranking
`src/llama-moe-profile.cpp:107`.

A partial STRP ranking with, for example, one entry `(0,0)` is "layer order" by the loop. It is not used, though it is real. Require `n >= n_expert` (at least one full layer of evidence) before the layer-order verdict.

### 14. nit: the warm-up log label is wrong in an edge case
`src/llama-moe-cache.cpp:1617`.

`prof.n_layer > 0` selects the label ", warm start from a profile". It stays true when `prefill` skipped every group because of a differing expert count. Track `n_placed > 0` and use that.

### 15. nit: doc accuracy
- `docs/moe-cache.md`: "a profile entry that the session does not use is evicted like any other". The class is not decayed, so entries placed with a high CRF (class 3-7) evict 8-128x slower than a class-0 entry (see finding 7). Reword.
- `docs/moe-cache.md`: it does not say that `--moe-cache-profile` and `--moe-cache-profile-save` do nothing without `--moe-cache-mib`, or that the learned profile counts only lookups of 32 tokens or fewer (not large prefill batches).
- `docs/research/basalt-port-2026-12.md`: "four launches: cold; the Basalt profile; a learned profile; the plain LRU". `tier_cold` is the plain LRU, so that is three comparisons. Likewise "9 launches" (`swift_port_jobs.py:59`) and "the same 16 requests" (`:71`) are stale. There are 13 launches by default, and `cat8` is 8 requests.
- The same doc says "a few seconds" for the fill without the page-cache caveat of finding 9.

### 16. nit: job estimate for job 4
`swift_port_jobs.py:103` gives 15 minutes for three variants, each with a 31 GB load plus an up-to-8192-token struct decode, a 16k prefill and a 64k prefill. From the earlier fork_bench timings that looks closer to 20-25 minutes. `kill_at 2` would then kill job 4 at 30 minutes. Re-estimate after finding 1 is fixed.

### 17. nit: converter edges
`basalt_to_gguf.py` `main()`, `Sections.__init__`.

- `--verify` with `--parts` including `mmproj` or `dflash2` raises `KeyError` or a missing-file error if the pack lacks that section.
- The `GGUFReader` memmaps stay open for the process, which holds the files on Windows.
- `verify_dense_i8` rebuilds the BF16-kept tensors by the stated formula. It proves the pack's int8 equals that function of the BF16 copy, not that the engine uses the same one. This is acceptable and the doc says so.

## Checked and found correct

MoE cache (`src/llama-moe-cache.cpp`)
- Key layout: `make_key(il, e) = il*n_expert + e`, so `n_picked.data() + make_key(il, 0)` is contiguous per layer, and `llama_moe_profile_merge` indexes it as `[e]`.
- `place()`: `n_filled` starts at 0, and the first empty slot is `n_filled` because the empty slots stay at the head of list 0. `move()` is correct when the slot is the head or the tail, and for class 0. `key_of[s] < 0` is asserted. Reverse iteration of the ascending-p sort puts the most used at the MRU end. The later victim path (`candidate` returns an empty slot first, then `n_filled++`) is consistent with `place`.
- `prefill()` never places more than `n_slots`: `cand.resize(min(.., n_slots))`. It skips any group whose `ref[0]->ne[2]` differs from `prof.n_expert`, and a group with `n_slots == 0` (its `lru` is never initialised, and it is skipped).
- `prefill()` offsets: `e*expert_size`, `s*expert_size`, `e*rows` and `s*rows*sizeof(float)` are all promoted to 64-bit. Bank `nb[2]` equals the tensor's (asserted in init). Scale banks and per-expert scalars match the existing upload code. Scalar scales use no bank and are skipped.
- Timing and lifetime: `prefill()` runs in the `impl` constructor, after the banks, the slot maps and `l.scales` exist (`!no_alloc` only). `ggml_backend_tensor_set` is synchronous. The slot maps reach the device on the first `copy()`, and `copy_experts` reads the host `slot_map`, so large batches see the warm state. `sched_reserve` runs afterwards and does not touch the banks.
- A throw from `load_profile` happens before `~impl` would run. The device buffers are smart pointers, so there is no leak. A failed `save_profile` is not fatal.
- Destructor path: `~impl` calls `log_stats()` then `save_profile()`. No graph is running then. A context with zero lookups writes nothing (`n_new == 0`), so a failed or aborted start does not overwrite a profile. `no_alloc` dry runs return before `profile_save` is set.
- `save_profile` for multi-group and multi-GPU: it uses `groups[layers[il].ig].lru`, skips layers with `ig < 0`, and skips groups whose `lru.n_expert != n_expert_model`. A group with `n_slots == 0` has an empty `n_plans`, which is guarded.
- Member initialiser order matches declaration order. `n_cached_layers` counts only groups with `n_slots > 0`. `n_small_lookups++` is evaluated only when `small` is true (short-circuit), so the window counts small lookups only.
- `common_base_params_to_speculative` clears both paths. `examples/speculative` sets `moe_cache_size = 0`. The only other readers of `moe_cache_profile*` are `common_context_params_to_llama` and the context constructor. The context copies the save path into a `std::string`, so the `const char *` lifetime is fine.

Profile code (`src/llama-moe-profile.cpp`)
- Merge math: the lookup-weighted mean, the clamp to [0, 1], and the cap on weight only (not on the mean) are correct. Layers out of range and `n_plans <= 0` are no-ops.
- Basalt v1 header and size checks (`n == n_all`, `u32(16) == n`, `size == 20 + 8n`) come before any allocation sized by `n_all`. STRP offsets (24) and entry size (4) match `common/expert-profile.h`. Duplicate and out-of-range entries are refused. The layer and expert bounds use the file's own `nl` and `ne`. Entries for layers at or above the model's are dropped.
- LMCP: size equality is checked before any read, shares are in [0, 1], weights are non-negative and not NaN. Fewer or more layers than the model are handled and tested. A byte-for-byte round trip is tested.
- `n_expert > 65536` and `n_layer <= 0` raise `invalid_argument`. The cache converts it to `runtime_error` with the path, so the message is clear.

MTP draft head (`src/models/qwen4exp.cpp`)
- `ggml_set_rows` shapes meet the assertions at `ggml/src/ggml.c:4210`: `a = [1, n_voc, n_out]` and `b = [1, n_k, n_out]` agree on ne[0], ne[2] and ne[3]. `c` is `[n_k, 1]` I32 with `c->ne[3] == 1`, `b->ne[1] == c->ne[0]`, and `b->ne[2] % c->ne[1] == 0`. The result is a view of the `ggml_fill` output, which owns its buffer, so the scatter never writes into a weight or graph input. `lk` is the contiguous output of a matmul, so the reshape is valid. The graph matches the qwen35 pattern line for line.
- `n_voc = model.output->ne[1]`, so the logits row width is unchanged for the sampler. `LLAMA_MTP_DRAFT_HEAD_OFF` is read once. A missing `draft_head_ids` gives a load error.
- Draft semantics: the sampler sees `-inf` outside the draft vocabulary, so the draft token is always a listed id, as the doc says.

Converter (`scripts/basalt/basalt_to_gguf.py`)
- Verify is independent of the writer: it rebuilds from the GGUF with SHA-256 per section and also requires the byte count to match. Uncovered gaps are filled with zeros, so extra pack bytes make the hash differ. Q8_0 scales are checked to be exactly `00 3c`. The BF16-to-F32 widening is checked by `f32_to_bf16_exact`.
- Closures in `plan_*` bind loop variables by default arguments. The `.scale` name derivation (`name[:-7]`) is correct for names ending in `.weight`. `int8_rows_to_q8_0` and its inverse agree on layout. The `draft_vocab` check (unique, within `n_out`) is right.
- `write_gguf` compares written and expected bytes per tensor and dies on mismatch. `dflash2_add_draft_vocab` passes shapes and types as `GGUFWriter` expects (uint8 byte shape for Q8_0, I64 for `d2t`).

Harness and jobs
- Server cleanup in `q4_serve.one_launch`: `finally` kills the server after any exception, including `SlowRun`. The monkeypatches of `server_cmd`, `requests_of` and `do_request` are applied before use, and `one_launch` resolves them as module globals. The environment is restored after each launch.
- The log regexes (`WARMUP`, `WARMSTART`) match the exact formats the fork prints.
- Reasoning: cat requests use xhigh, sanity and image use low, and job 3 declares the thinking-off exception. The KLD reference size is about 4 GB, which matches `n_ctx/2` scored tokens times the 248k vocabulary times 2 bytes. `swift_kld.py` kills its subprocess in `finally`.
- `fork_bench.py` splits its flags with `posix=False`, so the backslash paths and the `-ot` regex survive.

Public safety (part A)
- I searched both commits (diff and messages) for drive letters, `/Users`, `/home`, user and machine names, emails and the project name. The only match is the commit author line, which is the public GitHub noreply address. Docs and code comments contain no local paths. The Co-Authored-By trailer is the standard form.

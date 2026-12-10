# Defect sweep, 2026-12

Every failure that an earlier round recorded as "pre-existing", "the same on main" or "not fixed", rerun on `main`
(`332742de2`) with a clean harness: CPU builds (shared and static, `CUDA_VISIBLE_DEVICES=-1`), the server tests with
the conftest's per-test server shutdown in place. Each one is either fixed at its cause with a test, or shown with
evidence to be something else. Written by an AI agent (Claude Opus 5.5).

## Result

| Item | On `main` | Cause | Outcome |
|---|---|---|---|
| `test-batch-alloc`, `test-server-component`, `test-kv-mean-center` not built | build and pass (static build) | MSVC C2131/C2664 and a removed saver constructor | fixed in the Prism merge's second round; nothing to do |
| `test-chat` aborts | passes | the tool-call corruption check was skipped after malformed-UTF-8 recovery | fixed in the same round |
| `test-backend-ops -b CPU` aborts at `GET_ROWS(type=pq2_0m)` | 30,723/30,723 pass, no exclusion | no CPU gather for PQ2_0M | fixed in the same round |
| `test-ngram-cache-draft` | passes | the allocation probe assumed the libstdc++ sizes | fixed in the same round |
| `test-kv-tail` flaky | 10/10 runs pass (and `test-kv-tail-k` 10/10) | random fixture weights | fixed by the fixed-seed fixture |
| Python tests (`test_conversion_fp8.py`, `test_kv_cache_scales.py`) | 38/38 and 1/1 with an interpreter that has torch | Windows Store `python3` stub; a mapped file kept open | fixed in the Prism merge's second round |
| **`test-fp8-kv` fails** (new: nobody ran it) | **fails** (nmse 1.27e-5 > 1e-5) | the K-cache calibration tag renamed the post-RoPE `Kcur-<il>` | **fixed here**, see below |
| **CI red on `main`** (new) | the push run of `332742de2` failed in "Compiler cache" | the runner image dropped `unzip` | **fixed here**, see below |
| Static-only tests never ran in CI | 16 CTest entries (13 test programs and the FP8 fixture generators) outside the shared build | CI tested a shared CPU build | **fixed here**: CI tests a static build |
| EAGLE3 with an image commits tokens the target does not | not a drafter defect on the CPU; GPU check pending | the target itself, with a turbo4/turbo2 cache, is at near ties after an image | see below |
| CUDA warnings `#221-D` (`common.cuh`, `fattn-mma-f16.cuh`), `#177-D` | present | upstream code (the `-INFINITY` sentinels, an unused `constexpr` in one branch), the same in upstream `master` | left as upstream has them |

Items of the earlier reports that were already resolved and checked again here: the two server bugs of the 2026-12
convergence (`test_ctx_shift_vision.py` 4/4 and `test_speculative.py` 21/21 on `main` with the corrected runner), the
DFlash refusal on M-RoPE draft caches (rollover by a rebuild since round 4 of `--spec-draft-auto`), the Pascal
FlashAttention fix (the sparse-V skip is compiled out below Volta), the draft-position rule (pinned by
`test-draft-target-positions`).

## `test-fp8-kv`: the calibration tag renamed `Kcur`

`test-fp8` is built only in static builds on Windows (it calls functions `llama.dll` does not export), so no CI run
had it. On `main` it fails deterministically:

```text
test-fp8 --models build-cpu-static/tests/test-models-fp8-kv --kv
E FP8 attention: flash=disabled scaled=0 offload=1 nmse=1.27e-05
tests/test-fp8.cpp:470: GGML_ASSERT(std::isfinite(error) && error < 1e-5) failed
```

Upstream's `test-fp8` (at the merged upstream commit `4f96610ea`) passes on the same fixture files, the fork's fails on
upstream's fixtures as well: the library, not the fixture. The test captures `Qcur-0`, `Kcur-0`, `Vcur-0` with an eval
callback and recomputes the attention. `build_attn()` (and `qwen35`) tagged the K tensor written into the cache for
`llama-kv-mean-center` with `cb(k_cur, "k_cache_in", il)`; `cb()` names the tensor, so the post-RoPE K lost the name
`Kcur-<il>` and the callback got the projection before RoPE under that name. With four tokens at positions 0-3 the
error is small, just over the bound. Removing only that line made the fork's test pass.

The fix (`cb_tag()`): the tag is a `GGML_OP_VIEW` node over the whole tensor, named `k_cache_in-<il>`, made only when
an eval callback is set, so inference graphs are unchanged (no extra node between a RoPE and its cache write, which a
backend may fuse). The cache writes read the view in place of the tensor: a view that is a graph output keeps its
source allocated to the end of the graph (`ggml-alloc.c` frees a view's source after the view's own consumers), which
in the first version of this fix cost one K tensor per layer in every run with an eval callback (imatrix, eval-callback
and the like; found by the review). With the view consumed, `llama-kv-mean-center` reserves the same compute buffer as
`main` (16.40 MiB on stories15M). `ggml_view_tensor()` does not work for the tag: it makes an op-less tensor, which the
graph keeps as a leaf without a backend (`ggml-alloc.c`: `GGML_ASSERT(buffer_id >= 0)`). `llama-kv-mean-center` writes
a byte-identical bias file before and after the change (stories15M, 4 x 128 tokens); it parses the exact name
`k_cache_in-<il>`, so it saw one tag per layer before and after. `test-kv-mean-center` now matches names exactly as
the tool does and checks that every layer's post-RoPE K still carries `Kcur-<il>` with the tag present (`main`'s
library: 0 of 2 with an F16 cache).

## CI

- **No push build of `main`.** `main` only fast-forwards to a head a dispatch run has already built, so its push build
  repeated that run (the push of this round's head: 19 min, the same result as the dispatch at the same commit). The
  push trigger keeps `integration/**` and `int/**`; a run on `main` is a manual dispatch. (Added after the review.)
- **Compiler cache.** The push run of `332742de2` failed after 32 s: `ggml-org/ccache-action` unpacks the Windows
  ccache zip with `unzip` from Git's shell, which `windows-2022` image `20261207.389.1` no longer has (exit 127); the
  dispatch run of the same commit an hour earlier had image `20261129.381.1`. The workflow now installs the same
  ccache release itself (Windows `tar`, `ccache.exe` checked against the sha256 in the action's own metadata) and the
  action's install mode `detect` uses it ("ccache installed at ...\ccache-bin\ccache.exe" in the run's log).
- **Static CPU tests.** The CPU-test step builds with `-DBUILD_SHARED_LIBS=OFF`. A Windows shared build leaves out
  every test that calls functions `llama.dll` does not export (test-chat, test-fp8, test-sampling, test-kv-cache, the
  grammar and tokenizer tests, test-ngram-cache-draft and others); the static build has all of them and every test
  of the shared build: 104 tests here against 88 (16 more entries: test-batch-alloc, test-chat, test-fp8-kv and
  -requantize with their two fixture generators, the grammar tests, test-json-schema-to-grammar, test-kv-cache,
  test-kv-mean-center, test-ngram-cache-draft, test-sampling, test-tokenizer-1-llama-spm, test-unicode). The subject of
  the commit says "18 tests": that is the number of programs the Prism merge listed as static-only; 13 of them are
  registered tests in this tree. The shared build is still what the CUDA job packages.

## EAGLE3 with an image

The 2026-12 follow-ups saw Gemma 4 26B-A4B with its EAGLE3 speculator write "29, 30, 3, 32" after an image where the
target alone writes "29, 30, 31, 32" (RTX 5080, `-ctk turbo4 -ctv turbo2`, `--spec-draft-n-max 4`, ctx 4096), and
called it an EAGLE3 defect with media. Rerun on the CPU build of `main` with the same models and cache types, greedy,
with the top-5 log-probabilities of every generated token: four requests (counting to 60 without an image; "count to
400" after an image and before it; the headline of `tools/mtmd/test-1.jpeg`), 300 tokens each, EAGLE3 and the target
alone.

| KV cache | EAGLE3 against the target alone | the target's smallest top-1/top-2 margin |
|---|---|---|
| F16 | token-identical on all four requests; both count correctly | 7.6 nats (image requests), 5.3 (text) |
| turbo4 K / turbo2 V | identical on three; on "count, then image" the first difference is at token 168, after "43, 44, 4": EAGLE3 '5' (-0.45; '4' -1.01), the target alone '4' (-0.66; '5' -0.75) | 0.094 nats there; 0.61 on "image, then count" |

With the turbo cache **the target itself miscounts after an image**: it writes "21, 20, 22" (both runs, identically)
and "44, 44" (the target alone; EAGLE3 writes "44, 45" there). The one EAGLE3 difference is at a 0.09-nat tie, where
a verify batch and a one-token decode round differently. That is the expected limit of greedy speculative decoding on
kernels that are not batch-invariant, made visible by a cache that leaves the model nearly undecided. No EAGLE3 code
was changed. The same comparison on the GPU (both cache types, with the log-probabilities the original runs lacked) is
the open part.

A practical note for vision with Gemma 4: on these requests the turbo4/turbo2 cache took the target from margins of
7.6 nats to 0.09 after an image (text-only counting kept 3.6). A higher-precision V cache is the first thing to try
when a Gemma 4 vision answer looks off.

## Review

An independent review (Claude Sonnet 5.5, read-only,
[`reviews/2026-12-defect-sweep--claude-sonnet-5.5.md`](reviews/2026-12-defect-sweep--claude-sonnet-5.5.md), committed
unedited) of `332742de2..7567eb262` approved with two should-fix items and no must-fix. Outcomes:

| Item | Outcome |
|---|---|
| 1 the docs said the tool saw duplicate tags before | Corrected: the tool parses the exact name and always saw one per layer; only the test's prefix probe saw the `(reshaped)` views. The probe now matches names exactly, as the tool does |
| 2 the terminal tag view keeps each layer's K allocated to the end of the graph whenever an eval callback is set | Fixed: `cb_tag()` returns the view and the cache writes read it, so it is not a graph output; `llama-kv-mean-center` reserves the same compute buffer as `main` and writes the same bias file |
| 3 the CPU-test step took 15 min on the first run (4.5-6.5 before) | Partly a cold compiler cache for the new object set; the next runs' step time is in the round's report. Accepted: it is the price of running the 16 tests that ran nowhere |
| 4 duplicated ccache version and sha256; no download timeout | `--max-time 300`; the comment says to update both with the action's pin |
| 5, 6, 10 the ccache step's security, `install: detect`, the other doc statements | Checked correct by the review; nothing to do |
| 7 a shared CPU build is no longer tested | The workflow comment says what rests on the shared CUDA build (the DLLs' exports for the packaged tools); the 88 shared tests run in the static build |
| 8 "18 tests" in a commit subject | Explained above; published history is not rewritten |
| 9 the new probe is loosely coupled | Exact name matching, and the tag count is checked against the model's layer count |

## Tests (this branch)

| What | Result |
|---|---|
| static CPU build, CTest | 104/104 (`main`: 103/104, `test-fp8-kv` failing) |
| shared CPU build, CTest | 88/88 |
| `test-fp8 --kv` | gemma3-dense and llama-dense pass (llama-moe skipped by the test) |
| `test-kv-mean-center` | passes; fails on `main`'s library with the new check (2 of 4) |
| `llama-kv-mean-center` | the bias file is byte-identical to `main`'s |
| `test-backend-ops -b CPU` | 30,723/30,723 on `main` |
| server pytest (`test_ctx_shift_vision.py`, `test_speculative.py`) | 25/25 on `main` |
| CUDA build (sm_120a) | compiles |
| CI `windows-cuda.yml` | run 48429077688: success, static CPU CTest 104/104 on the runner |

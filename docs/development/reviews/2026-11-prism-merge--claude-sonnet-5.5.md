# Review: merge of Prism `prism` (43f31f400) into the fork, 2026-11-29

Written by an AI model, Claude Sonnet 5.5 (`claude-sonnet-5-5`), as an independent
reviewer. It was not written by the implementer of the merge, and it is committed
unedited.

Reviewed (branch `integration/prism-2026-11-26`, head `3588b3673`):

- `868449fa1`: merge of Prism `prism` 43f31f400 (120 commits past d12ca13bb) into
  `main` 13c3941f7. Parents 13c3941f7 and 43f31f400.
- `eda184843`: `--spec-draft-window` and the depth-max draft sizing only for MTP
  drafts with their own KV.
- `ac0d435e4`, `3588b3673`: `.github/workflows/windows-cuda.yml` rewritten (CUDA 12.8,
  sm_61 and sm_120, artifact only), README/docs lines.

The implementer's own report ("the implementer's local report") was read and its
claims were checked where stated below. Nothing was built and no GPU was used. The
only things run were `git` and `gh` read commands, one HTTPS GET of NVIDIA's public
CUDA 12.8.1 redistributable manifest, and the already built CPU test binary
`test-grammar-integration` (it passed).

## Verdict

- Safe to merge to main as is: **no**.
- After the listed fixes: **yes**. Fix I-1 (a three-line guard) and the documentation
  items, then run the GPU gates the implementer lists in its section 6 and that
  AGENTS.md requires for CUDA, server-cache and speculative changes. Neither the
  implementer nor this review could run them. Per AGENTS.md, publish a backup
  branch/tag before pushing the convergence to `main`.
- Not yet: nothing found in review blocks the merge. The only blocker is the unrun
  GPU acceptance (all CUDA kernels, the server prompt-cache port under load, the
  three acceptance stacks), which this review cannot substitute for.

## Findings

No Critical findings.

### Important

**I-1. `prism.hadamard` is accepted for every `LLM_ARCH_DFLASH` model, including the
DSV4/ML4 backbones whose graph does not apply the transform.**
`src/llama-model.cpp:2387` adds `case LLM_ARCH_DFLASH` to the arch allow-list of
`load_hparams_hadamard`, and `:2398` and `:2422` make `fc.weight`, `attn_conv_proj`
and `ffn_conv_proj` foldable. The comment at `:2387` says "dflash.cpp reads ...
only through build_lora_mm". That is true for `src/models/dflash.cpp`
(`build_lora_mm` at lines 342, 506-508, 651-659, 705, 747) but not for the other
graphs that `LLM_ARCH_DFLASH` also selects in this fork. `src/models/dspark.cpp`
reads weights with plain `ggml_mul_mat`: `layer.wq` (line 807, a `LLM_TENSOR_ATTN_Q`
tensor, name `attn_q.weight`, which `is_foldable_weight` accepts), `wk_b` (817),
`wv_b` (844), `wkv_a_mqa` (724), `wo_a` (628). Only `build_lora_mm`/`build_lora_mm_id`
consult `hdmd` (`src/llama-graph.cpp:1836`). This is the risk the implementer
listed (item 4); it is real as described.
Failure scenario: a DSV4- or ML4-backbone DFlash GGUF carrying `prism.hadamard`
metadata loads without error (the arch check passes), the folded `attn_q` weight
`W*D*H` is multiplied by the un-rotated activation, and every attention layer
returns wrong values. Nothing reports it; output is plausible-looking garbage and
speculative acceptance collapses. No such file exists today, but the merge is what
turned the previous clean refusal ("arch is not verified") into silent acceptance.
Fix: refuse the unverified backbones. `load_tensors_hadamard()` runs after the arch
hparams are loaded (`src/llama-model.cpp:2295`), so there it is enough to add
`if (arch == LLM_ARCH_DFLASH && (hparams.dsv4_hc_mult > 0 || hparams.n_lora_kv > 0)) throw std::runtime_error("prism.hadamard: DSV4/ML4 DFlash backbones read weights outside build_lora_mm");`
when the maps are non-empty. I read `src/models/dflash2.cpp` only partly (its layers
go through the shared `graph_base::build_layers`, which uses `build_lora_mm`); a
test that loads a tiny DFlash2 file with the metadata would settle that variant.
A cheap unit test for the guard: extend `tests/test-prism-hadamard-skip.cpp`.

### Minor

**M-1. The depth-max `GGML_ASSERT` is not scoped to what it protects.**
`tools/server/server-context.cpp:5043-5046` asserts
`tokens.back().pos[0] < depth_max + n_batch` whenever `--spec-draft-depth-max > 0`,
`--spec-draft-window == 0` and one slot, for every draft kind. Its premise is "the
draft context was sized for depth-max" (`common/speculative.cpp:4976`), which now
holds only for own-KV MTP. For a Gemma assistant (kept at target size by
`eda184843`) or a DSpark/DFlash draft the assert protects nothing and can only
abort the whole server. I could not construct a normal input that trips it (a view
holds at most `n_batch` tokens and starts at or below the cutoff; M-RoPE positions
are smaller than slot indices). Remaining exposure: a view larger than `n_batch`,
e.g. a media chunk, if one exists. Fix: apply it under the same predicate as the
window trim, and turn it into `spec_process = false` plus one warning.

**M-2. Two different predicates decide "MTP draft with own KV".**
Init sizing (`common/speculative.cpp:5008-5021`) shrinks the draft context for any
`draft-mtp` spec unless the draft model's architecture string is `gemma4-assistant`
or `gemma4_assistant`. The server trim (`server-context.cpp:5055-5057`) applies when
`llama_get_ctx_other(ctx_dft) == nullptr` and the types list contains `draft-mtp`.
They agree today (only the Gemma assistant gets a `ctx_other` under
`LLAMA_CONTEXT_TYPE_MTP`, `src/llama-context.cpp:236-243`). They would disagree for a
future MTP model that shares KV, and for a DSpark sidecar with its own embeddings
(`ctx_other == nullptr`, `llama-context.cpp:246-254`) launched with a types list that
contains `draft-mtp`. In the first case the context is shrunk but never trimmed
(draft context fills), in the second a private-window context would be trimmed in
target positions. The fork identifies DSpark "from the model, not from --spec-type"
(`speculative.cpp:2063-2066`), so the same rule should be used here. Fix: one helper
(for example "draft context owns its KV and uses target positions") used by both
places, decided from the created context rather than from the arch name.

**M-3. Windows workflow: `cuda_archs` reaches a `cmd` command line unescaped.**
`.github/workflows/windows-cuda.yml:63` puts the dispatch input into an env var and
the `cmd` Build step expands `%CUDA_ARCHS%` inside quotes (lines 169-171), so a value
containing `"` and `&` runs extra commands. Starting a dispatch needs write access
and the job has `contents: read` and no secrets, so nothing is escalated; the
`ref` input only goes to `actions/checkout`'s `with:` and is not injectable. Fix:
validate in the `meta` step (`if ($env:CUDA_ARCHS -notmatch '^[0-9a-z;-]+$') { throw }`).

**M-4. Workflow supply chain: what is pinned and what is not.**
Verified: the four actions are pinned to commits, and each commit is the current
target of the tag the comments name (`gh api ... matching-refs/tags`: checkout `v6`,
cache `v5`, upload-artifact `v7`, ccache-action `v1.2.24`); all seven NVIDIA archive
sha256 values equal those in NVIDIA's published `redistrib_12.8.1.json`; permissions
are `contents: read`; `persist-credentials: false`; the dependency check uses
`dumpbin` on every packaged binary. Not pinned or not content-verified: `choco install
ninja` (line 161, current version, no hash), the prebuilt web UI that CMake downloads
by bucket path `b12643` (its sha256 file comes from the same bucket, so it detects
corruption, not tampering) and BoringSSL by git tag (`vendor/cpp-httplib/CMakeLists.txt:46`).
All of this ends up inside a public artifact. Upstream has the same exposure, so this
is a note, not a defect. If it matters: take Ninja from the runner image or verify
its hash, and record the UI archive hash in the repository.

**M-5. Workflow cache scope.** A dispatch from `main` with `ref=<untrusted commit>`
builds that code with `main`'s cache scope; a build step can write arbitrary
objects into the ccache entry that later `main` builds restore. The toolkit cache
is restore-only except on a miss. This only matters if the owner ever dispatches an
untrusted ref from `main`; say so in the workflow header, or dispatch from a branch.

**M-6. Workflow behaviour worth knowing.**
(a) `concurrency` with `cancel-in-progress: true` (line 54) cancels a cold 55-minute
build on the next push of the same ref; whether a cancelled job still saves its
ccache depends on the action's post step, which I did not check. (b) The artifact
contains machine code for sm_61 and sm_120a only, no PTX: on any other NVIDIA
generation (sm_75/86/89) it fails with "no kernel image", and `BUILD-INFO.txt` lists
only the two. Say so in `docs/build.md`. (c) Path filters and concurrency do what the
implementer says: positive patterns first, then `!**/*.md` and `!docs/**`, which is
the order GitHub evaluates; the `inputs.ref || github.ref` group key means a dispatch
without `ref` and a push of the same branch cancel each other, a dispatch with
`ref=<sha>` does not. The run list for the workflow shows the four runs the report
names (one failure, three successes). (d) `runs-on: windows-2022` depends on GitHub
keeping that image; not checked.

**M-7. Stale documentation after the workflow rewrite.** `AGENTS.md:81-83` still says
CI uses "Blackwell code generation, and publishes the complete tool suite with CUDA
runtime DLLs"; it now builds Pascal and Blackwell and publishes nothing (artifact
only). `docs/development/upstream-convergence-ledger.md:24` still says "private
single workflow" for a public repository.

**M-8. `Q1_0` quantization can now write a Prism-private type into an upstream-format
file.** `src/llama-quant.cpp:487` (Prism) maps the fallback of `Q1_0` (block 128) to
`PQ1_0` (type 144). Before the merge such a tensor raised "no tensor type fallback".
A `Q1_0` file (llama_ftype 40) that falls back for one tensor now contains type 144,
which no upstream reader accepts, with no message beyond the existing fallback
warning. Probably acceptable for this fork; consider naming the new type in the
warning.

**M-9. Test coverage left by the merge.** `tests/test-kv-mean-center.cpp` does not
compile (pre-existing, same line on `main`), so Prism's `09bd58268` change to
`tools/kv-mean-center/kv-mean-center.cpp` and the test's 104 new lines are
unexercised. `CMakeLists.txt` of the tests still lists it, so a full `cmake --build`
of the tests target fails on `main` as well as here. The CI builds named targets only
and is unaffected.

## Checked and found correct

1. **Prompt-cache port** (`tools/server/server-slot-sched.{h,cpp}`,
   `server-context.cpp`). Read the remerge diff and the resulting code. Prism's three
   behaviours are present: `find_better`/`has_better` (#28992) with `select()` taking
   the cache pointer; entry kept until both target and draft restores succeed (#32828,
   already the fork's rule: `load()` returns before `prompt = std::move(...)`);
   `cache_idle_slots()` and a single retry in `update_prompt_cache` (#30997). Fork
   behaviour intact: `draft_synchronized`, the spec payload moved out only after both
   restores, `restored`/`success` distinct, the lora rule (`lora_should_clear_cache`
   in `find_better`, so a slot made with another lora counts as empty), the
   busy-slot early return and the `f_keep` 0/0 guard. Consistency: `has_better` in
   `select()` and `find_better` in `load()` use the same function; the slot's own
   copy saved just before `load()` cannot win (strict `<` on both ratios and a skip for
   other-lora entries). `select()` returns `{id, false}` for a null cache or a
   stateless task exactly where the old code ANDed `update_cache` with them. No lock
   or lifetime changed (server loop is single-threaded; `states.erase(it, it)` yields
   the mutable iterator). The retry calls `cache_idle_slots(slot.id)`, which can evict
   the wanted entry through `prompt_cache->update()`; that only costs the retry.
   Not exercised: only `test-server-spec-state` ran (implementer); the server's
   python tests did not.
2. **`mmq-pq2-j128.cuh`.** `git diff 43f31f400 868449fa1` on the file is exactly the
   API rename (`expert_bounds` to `tile_spec`, `ncols_max` to `ncols_dst`) plus the
   fork's `fusion.gate`/`fusion.x_scale` guards; no `ncols_max` or `expert_bounds`
   remains under `ggml/src/ggml-cuda`. The dropped `ncols_max == ncols_dst`
   condition is vacuous with `tile_spec == nullptr`. The MMQ path asserts
   `!x_bias && !gate_bias` (`mmq.cu:221`), so the remaining `fusion` fields cannot
   reach the J=128 kernel. Shared memory is (2*128*36 + 64*36)*4 = 46,080 bytes
   (+4,096 for stream-k), under the 99 KB sm_120 limit. The `__CUDA_ARCH__ >= HOPPER`
   bodies are guarded on the host by `cc >= HOPPER` and `highest_compiled_arch`.
3. **`common/parsers/qwen3-coder.cpp`.** `think_close = has_response_format ? think_end
   : (think_end | peek(<tool_call>))` equals Prism's rule applied to the upstream
   layout; without a response format the grammar is unchanged. Ran the existing
   static build's `test-grammar-integration`: all pass, including Prism's new case.
4. **`llama-batch.{h,cpp}`.** `llama_ubatch::data_t` has 16 vectors; the pool reset
   clears all of them (the 13 Prism cleared plus `embd_row`, `embd_state_row`,
   `decision_group`). Only used with `LLAMA_MTP_PREFILL_LEAN=1`.
5. **`llama-context.{h,cpp}`, `llama-ext.h`.** The decode tail records the fork's
   `layer_inp` and `h_nextn` written events, then the read events, then Prism's
   `nextn_ev[k]` event; the destructor frees `nextn_ev`. `llama-ext.h` declares only
   Prism's two new functions; the others are public in `llama.h` (lines 1211-1245) and
   are defined in `llama-context.cpp`.
6. **Type and file-type IDs.** `GGML_TYPE_PQ1_0 = 144`, `GGML_FTYPE_MOSTLY_PQ1_0 = 130`,
   `LLAMA_FTYPE_MOSTLY_PQ1_0 = 144`, gguf-py `GGMLQuantizationType.PQ1_0 = 144`,
   `LlamaFileType.MOSTLY_PQ1_0 = 144` (the fork keeps 141/142/143 there, not Prism's
   128-130), `GGML_QUANT_SIZES[PQ1_0] = (64, 10)` equal to `sizeof(block_pq1_0)`.
   142, 143, 145, 240-244 and `GGML_TYPE_COUNT = 245` unchanged. Table entries:
   `ggml.c` type traits, quantize chunk and ftype switch, CPU traits, the CUDA traits,
   convert, get-rows, MMQ/MMVQ switches, `llama-quant.cpp`, loader names,
   `quantize.cpp`. For every file that mentions PQ1_0 in Prism's tree, the count of
   mentions in the merge is identical (scripted comparison, no differences). The GGUF
   reader rejects only ids without traits (`gguf.cpp:901`), so type 144 loads.
   `mmq-config-gcn.cuh` and `mmq-config-pascal-older.cuh` have no PQ1_0 entries in
   Prism either; they serve AMD GCN and pre-dp4a GPUs, which are not targets.
7. **`ggml-cuda.cu`, `rope.cu`, `norm.cu`, `common.cuh`, `fattn.cu`.** Read the whole
   `main` to merge diff of each. No duplicate or missing switch case (the build also
   passed); `supports_op` has PQ1_0 in both lists where Prism has it. The fusion
   predicate for RMS_NORM+MUL+ROPE adds M-RoPE/IMRoPE only for exact modes NORMAL,
   NEOX, MROPE, IMROPE (vision mode is excluded), rejects empty sections, and still
   rejects `n_offs != 0`; the fused kernel's position index and pairing equal
   `rope_multi`'s with `n_offs == 0`. `GGML_CUDA_PREFILL_OPT` defaults match the
   report's table: on for cc 800, 900-1000 and 1200-1299, off for 610 and for
   Ada. The FWHT/MMQ prefill path requires an MMQ consumer, `!mmvq` and cc >= Turing;
   `ggml_cuda_mul_mat` has no branch between those checks and MMQ that could bypass
   it for PTQ1_0/PQ2_0 (few-row MMQ has no unit size for them; the Hopper wgmma branch
   is opt-in on Hopper only). `norm.cu` only gains an opt-in kernel. The FA change
   (whole K/V blocks) does not affect turbo KV, whose cache pads heads to 128
   (`llama-kv-cache.cpp:1608,1632`).
8. **`common/speculative.cpp`, `server-context.cpp`, `llama-model.cpp`,
   `qwen35.cpp`.** Merge result differs from `main` only by Prism's hunks and the
   follow-up. The MTP init keeps `op_offload = false` and `ctx_other`. The window and
   depth-max options default to 0; with both at 0 the new code paths are not taken.
   `qwen35.cpp` changes one line (lean prefill implies the K/V-only head pass).
9. **Follow-up `eda184843`.** Without the options nothing changes (guards on
   `n_window > 0`; the sizing block runs only when `capped < n_ctx`). Own-KV MTP
   (embedded Qwen NextN or a separate MTP file): trimmed and sized, as Prism intended.
   Gemma assistant: `ctx_other` set, so not trimmed; draft context restored to the
   target size, both arch spellings covered (`llama-arch.cpp:67` and the legacy
   name). DSpark/DFlash: own embeddings give `ctx_other == nullptr`, but they are
   only reached under a non-MTP spec type, so the types check excludes them, then one
   warning; DFlash with borrowed embeddings has `ctx_other`. The DSpark 4096 cap
   still applies after the Gemma override. See M-1 and M-2 for the two soft spots.
10. **Public content.** Searched every added line of `13c3941f7..3588b3673` and all
    four commit messages for drive letters, user/machine names, e-mail addresses,
    IP ranges and home paths: the only hits are the install folder of the CUDA toolkit on the CI runner, inside the workflow.
    Author and committer are the repository's existing noreply identity; commit
    bodies name Prism's public contributors (as their imported authorship) and the AI
    agent. The workflow comments name GPU models (RTX 5080, GTX 1080) as examples
    only.
11. **Sampler, n-gram, hadamard-skip.** `common_topk_shortlist_exact` keeps the
    top-k result identical when penalties only lower logits (tie and border
    handling reviewed); `ngram_cache` reuses a member buffer on serial calls.
    `skipped_tensors` is filled only on the `TENSOR_SKIP` path of `create_tensor`.
12. **Conflict hunks in Metal, Vulkan, SYCL and the x86 `quants.c`** read sensibly
    (both sides kept; the fork's `AVX2 || AVX512F` guard stays on the Q2_0 helpers).

## Not checked

- Anything that needs the GPU or a model: CUDA kernels at run time (PQ1_0, PTQ1_0
  J=128 and per-block scale, GDN L8P, FWHT_MMQ(+GLU), the GQA-6 FA tiling,
  RMS_NORM+MUL+(I)MROPE), numerics, the prompt cache under load, `LLAMA_MTP_PREFILL_LEAN`.
  With `GGML_CUDA_PREFILL_OPT` defaulting on for cc 12.x, the RTX 5080 gets new default
  paths whose only evidence is Prism's measurements on other cc 12.0 hardware and the
  implementer's sm_61 run.
- The PQ1_0 CPU/CUDA kernels line by line, Prism's `mmq-load-tiles.cuh`,
  `mmq-vec-dot.cuh`, `mmvq-ptq1_0.cuh`, `gated_delta_net_l8p.cuh`, `fwht.cu` (auto-merged,
  Prism's own code; only structure and call sites were read). I did not re-run
  `test-quantize-fns`.
- Metal, Vulkan, SYCL, OpenCL, WebGPU, Hexagon, HIP and MUSA content beyond the
  conflict hunks (including whether Vulkan has PQ1_0 shaders).
- Interaction of `prism.hadamard` with the fork's merged qkv+gate virtual tensors
  (`TENSOR_SKIP_IF_VIRTUAL`); not new in this merge.
- The implementer's second-machine results and the CI run logs (only the run
  conclusions were read through the API); the NVIDIA archives themselves (only their
  published hashes); the server's python test suite; Windows image availability.

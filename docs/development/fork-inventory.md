# Fork functionality inventory

This is the reviewer-facing list of the fork's own features: where each one hooks into files that upstream also owns,
which backends run it, which tests would notice if it vanished, and how to see at run time that it is engaged. The hook
sites that matter most are also a machine-readable table, checked by a script and by CI (see "How to use").

Why it exists: the upstream merge `dce2c2b08` (2026-08-21) silently dropped the CUDA dispatch of the TQ3_1S / TQ4_1S weight
types from `ggml/src/ggml-cuda/ggml-cuda.cu`. The operations then ran on the CPU, results stayed correct, no test failed,
and the loss was found four months later. A hook that is lost this way is invisible to a build and to the existing tests.

## How to use

**What there is**

| Piece | What it is |
|---|---|
| `docs/development/fork-hooks.tsv` | One row per hook site: `feature_id`, `file`, `scope`, `regex`, `min_count`, `status`, `note`. |
| `docs/development/fork-orphans.tsv` | Fork-owned files that some other source file must reference (a file nobody includes or calls is dead code). |
| `scripts/check-fork-hooks.py` | Python standard library only. Reads the tables, cuts each row's scope out of the file, counts the regex matches (comments are removed first), prints one line per failure. Exit status 1 if a `required` row is below `min_count` or its file or scope is missing. |
| `.github/workflows/fork-hooks.yml` | Runs the script on every push and pull request, on a plain Linux runner, without a build. |
| this file | The explanation: what each feature is, where it hooks in, what notices a loss. |

**When to run it**

- Before an upstream merge is committed and again on the merged result: `python scripts/check-fork-hooks.py`. Every failure
  is a hook the merge dropped or moved: restore it, or, if the hook really moved, edit its row and say why in the commit.
- Whenever you change a file that has rows in the table.
- To check a commit without a checkout: `--ref <git ref>` (reads the files with `git show`). `--features a,b` restricts the
  run to feature ids, `--files <regex>` to files whose path matches, `-v` prints the rows that hold,
  `--known-loss-as-required` shows what a tree that restored the known losses would do. `--tsv <path>` uses another table.

**Adding a hook**: when you add code inside a file that upstream also owns, add a row in the same commit.

- `file`: path from the repository root.
- `scope`: `(file)` for the whole file; otherwise a function, struct, namespace or array initializer name, optionally
  followed by ` > case LABEL` to take only the statements of one `case` (`ggml_backend_cuda_device_supports_op > case GGML_OP_MUL_MAT`
  selects the type list of MUL_MAT and MUL_MAT_ID in the CUDA backend). Steps are separated by ` > `. A scope that is not
  found is an error for that row; the script never falls back to the whole file.
- `regex`: a Python regular expression counted in the scope. Prefer an identifier that proves the hook (a type name
  inside the right `case` list, a call to a fork function) over a name that occurs all over a large file. String literals
  count (an environment variable name inside `getenv("...")` matches), comments do not.
- `min_count`: the number of matches the hook needs, usually 1.
- `status`: `required` or `known-loss`. `note`: one line of context, free text without tabs.
- Check the new row on the working tree, and check that it does not already hold at the upstream merge base
  (`--ref 4f96610ea --features <id>`), otherwise it proves nothing about the fork.

**`known-loss`** marks a hook the fork once had and does not have today. The row stays in the table so the loss is
visible in every run: it is listed in the output, it does not fail the run, and if the hook comes back the output says
"restored: flip to required". Never delete a row to make the check pass: restore the hook, or mark the row `known-loss`
with a note (and an entry under "Known losses") when the loss is accepted.

**GPU gate (maintainer, before merging to `main`)**: the script reads source text only. Whether CUDA still *accepts* an
operation is checked on a machine with a GPU, on a CUDA build:
`test-backend-ops -b CUDA0 -o MUL_MAT,MUL_MAT_ID,GET_ROWS,SET_ROWS,TURBO_WHT,GATED_DELTA_NET_REPLAY --required-support docs/development/fork-gpu-support.tsv`.
`docs/development/fork-gpu-support.tsv` lists the fork's ops and types that CUDA must run (backend, op, weight type,
activation type, note), seeded from this inventory. A case of a listed op and types that CUDA declines fails the run; a
plain run only prints it as "not supported" and passes. The ctest cases `test-backend-ops-required-support-*` check the
mode on the CPU. When an entry below says CUDA runs a new type or op, add the list line in the same commit.

### What the check does not catch

- A hook that is present but wrong: a `case` label that returns `false`, a changed condition, a kernel that computes
  something else, a label guarded by an `#if` that is off in the build.
- Run-time engagement on a GPU: whether the optimized path is really taken. A row only proves that the dispatch text is
  there; use the "Engagement" lines of the entries (`GGML_SCHED_DEBUG=2`, `GGML_CUDA_OP_TIMING`, the log lines) for that.
- Anything with no row. Entries marked "Hook table rows: none" and every hook line of an entry that the table does not
  cover are only prose. A feature added without rows is not protected.
- Moves and renames: a hook that moved to another function fails its row until the table is updated. That is intended, but
  it means the table needs a person to look.
- Anything outside C-like sources, CMake, Python and shell text (a binary, a generated file, a changed build flag).

## Known losses

All of these are rows with status `known-loss`. Output is unaffected in each case: the work runs on the CPU or the
facility is simply not there. "Since" is the merge commit that dropped it.

| What is lost | Since | What it means for a user |
|---|---|---|
| TQ3_1S / TQ4_1S weights on Metal (`N_R0_TQ*`, the rotation and matrix-multiply kernels) and on Vulkan (pipelines for dequantization, mat-vec, copy, set-rows; the shader files `dequant_tq4_1s.comp`, `mul_mat_vec_tq4_1s.comp` remain, unwired) | `dce2c2b08` | CPU only on those backends. |
| TurboQuant KV types (TURBO2_0, TURBO3_0, TURBO4_0) on Metal (set-rows, flash attention dequantization, TurboFlash) and on Vulkan (pipelines; `dequant_turbo3_0.comp` remains, unwired). Only `GGML_OP_TURBO_WHT` survives on both. | `dce2c2b08` | A turbo KV cache needs CUDA or the CPU. The convergence ledger names four backends for TurboQuant KV but proves only CUDA. |
| `gguf-py` constant for PQ2_0M | never added (no commit puts it in `constants.py`) | The Python tools cannot name this KV-only type; no model file carries it. |

**Restored** (2026-12-13, rows flipped to `required`): the CUDA dispatch of TQ3_1S / TQ4_1S weights (the `supports_op` labels
for MUL_MAT, MUL_MAT_ID and GET_ROWS, the call of the TQ mat-vec kernel, the include of `mmvq-tq.cuh`), the TQ backend-op
tests, and the `gguf-py` constants for TQ3_1S, TQ4_1S and TURBO2_0 / 3_0 / 4_0, all lost at `dce2c2b08`. The restore also
added rows for hooks the table did not cover (`ggml_quantize_chunk`, the CPU element-wise ops, CUDA GET_ROWS, the BF16
converters, the mmvq refusal, the MUL_MAT_ID guards, the new tests). Details: `docs/development/upstream-convergence-ledger.md`,
section "Losses of the 2026-08-21 merge". The review of the restore is `docs/development/reviews/2026-12-aug-merge-losses--claude-sonnet-5.5.md`;
what was done with each finding is in the same ledger section.

**Deliberately not restored** (no rows):

- The load-time TQ4_1S to Q8_0 conversion (`GGML_TQ_NATIVE`, `ggml_tq_convert_q8`). It changed a tensor's type at
  allocation and converted in a whole-tensor `set_tensor`; the current loader also uploads per slice, asynchronously and
  through `set_tensor_n`, which it did not cover, so it could leave Q8_0-typed tensors holding TQ4_1S bytes. The native
  path runs without it.
- The `ASM_MASM` branch of `project("ggml" ...)` and the `CMP0194` policy block in `ggml/CMakeLists.txt` (the two
  `windows-build` rows were removed with this entry). Upstream had the `CMP0194` block for five days (added in
  `acc37a42e`, 2026-04-14, removed in `09b4efa95`, 2026-04-19, because it broke MSVC builds) and never the `ASM_MASM`
  branch. The fork kept the block and added the `ASM_MASM` branch beside it (`aa1ccc1ae`, 2026-06-15); the 2026-08-21
  merge took upstream's file, which has neither. (This paragraph said "upstream never had either" until the review of
  2026-12-13.) A configure with the Visual Studio 18 2026 generator, CMake 4.4.3 and MSVC
  (CPU backend) succeeds on the current tree without them; CMake prints a `CMP0194` developer warning and nothing
  else. CI builds with Ninja, which never needed them.
- `test_set_rows_tq4_1s` in `test-backend-ops`. No backend of the fork writes TQ4_1S rows: CUDA's SET_ROWS never had the
  type (before the merge either), and the Vulkan pipeline is gone. On CUDA the test could only print "not supported", and
  on the CPU it would compare the CPU with itself.

Not losses, so not rows: the Metal GDN raw-gate and rows variants were dropped on purpose and `supports_op` refuses them
(`docs/development/upstream-convergence-2026-12.md`); the L8V verify kernel is documented as unreachable; the group-32
rotation data and `turbo-matrices.h` are abandoned experiments (listed as known orphans).

## Verification of this version

On `origin/main` (`51e8c951b`): `python scripts/check-fork-hooks.py` exits 0 and ends with

```
fork-hooks summary: 415 rows checked on working tree: 400 required ok, 0 FAIL, 15 known-loss still lost, 0 known-loss restored; orphan files: 0 warnings, 5 known
```

After the restore of 2026-12-13 (8 rows and one orphan flipped to `required`, 19 rows added, the two `windows-build` rows removed):

```
fork-hooks summary: 432 rows checked on working tree: 427 required ok, 0 FAIL, 5 known-loss still lost, 0 known-loss restored; orphan files: 0 warnings, 4 known
```

The 19 added rows and the 8 flipped ones all fail on `main` at `d63f9e85a` (the tree before the restore), so they prove the fork's code.

After the review of the restore (same day: the `test_set_rows_tq4_1s` row removed, the mmvq row changed to
`ggml_cuda_is_tq_weight`, rows added for `gguf_reader.py` and the three `gpu-support-gate` rows):

```
fork-hooks summary: 435 rows checked on working tree: 430 required ok, 0 FAIL, 5 known-loss still lost, 0 known-loss restored; orphan files: 0 warnings, 4 known
```

The four added rows and the changed mmvq row fail on `main` at `d63f9e85a`.

Would the check have caught the August loss? With the TQ CUDA rows treated as required (`--known-loss-as-required`), restricted to
the rows of `tq-weights` in `ggml-cuda.cu` (the rows of other files describe things that did not exist in the same form then):

```
$ python scripts/check-fork-hooks.py --ref 'dce2c2b08^1' --features tq-weights --files 'ggml-cuda/ggml-cuda\.cu|mmvq-tq' --known-loss-as-required
fork-hooks: checking dce2c2b08^1, table fork-hooks.tsv
fork-hooks summary: 5 rows checked on dce2c2b08^1: 5 required ok, 0 FAIL, 0 known-loss still lost, 0 known-loss restored; orphan files: 0 warnings, 0 known
(exit status 0)

$ python scripts/check-fork-hooks.py --ref dce2c2b08 --features tq-weights --files 'ggml-cuda/ggml-cuda\.cu|mmvq-tq' --known-loss-as-required
fork-hooks: checking dce2c2b08, table fork-hooks.tsv
FAIL tq-weights ggml/src/ggml-cuda/ggml-cuda.cu [ggml_backend_cuda_device_supports_op > case GGML_OP_MUL_MAT] /case GGML_TYPE_TQ3_1S:/ found 0, expected >= 1
FAIL tq-weights ggml/src/ggml-cuda/ggml-cuda.cu [ggml_backend_cuda_device_supports_op > case GGML_OP_MUL_MAT] /case GGML_TYPE_TQ4_1S:/ found 0, expected >= 1
FAIL tq-weights ggml/src/ggml-cuda/ggml-cuda.cu [ggml_backend_cuda_device_supports_op > case GGML_OP_GET_ROWS] /case GGML_TYPE_TQ[34]_1S:/ found 0, expected >= 2
FAIL tq-weights ggml/src/ggml-cuda/ggml-cuda.cu [ggml_cuda_mul_mat] /\bggml_cuda_mul_mat_tq\b/ found 0, expected >= 1
FAIL tq-weights ggml/src/ggml-cuda/ggml-cuda.cu /mmvq-tq\.cuh/ found 0, expected >= 1
WARN-ORPHAN tq-weights ggml/src/ggml-cuda/mmvq-tq.cu, ggml/src/ggml-cuda/mmvq-tq.cuh: no source file matches /mmvq-tq/ -- the include and the calls were lost at dce2c2b08; both files are dead code
fork-hooks summary: 5 rows checked on dce2c2b08: 0 required ok, 5 FAIL, 0 known-loss still lost, 0 known-loss restored; orphan files: 1 warnings, 0 known
(exit status 1)
```

Run over the whole `tq-weights` feature instead, `dce2c2b08^1` holds except two rows for `gguf_normalize_legacy_private_type`, a
function that did not exist yet; at `dce2c2b08` the merge also dropped the CPU type traits and dot products of the TQ types
(restored later by the convergence work), so those rows fail there as well.

The same run on Linux in CI (`.github/workflows/fork-hooks.yml`) gives the same counts as the local run on Windows.

## Reading an entry

1. Before an upstream merge, and again before merging to `main`, check every hook line below whose file the merge changed:
   the proving identifier must still appear in the named function or switch. A merge conflict resolved in favour of upstream
   is the usual way a hook disappears. The hook table does this for the lines it covers (each entry says how many rows).
2. A feature whose hook sites moved is not lost, but this document and the table must be updated in the same change.
3. "Notices GPU fallback?" says whether an existing test would fail if the CUDA path silently fell back to the CPU.
   Today the answer is "no" for almost every feature: `test-backend-ops` counts an unsupported op as not supported, not as
   failed, CI has no GPU, and the fork's CUDA tests print a skip when no device is present.
4. "Engagement" is the cheapest way to see, in a real run, that the optimized path is used.

General engagement tools: `GGML_SCHED_DEBUG=2` (upstream; prints the scheduler splits and which backend each node was
assigned to), `GGML_CUDA_OP_TIMING` (fork; per-op CUDA timing report), `test-backend-ops support -b <backend>` (yes/no per
op/type case, no allocation), the load-time log of the model loader, and the `llama_moe_cache:` / `kv tail` log lines
listed in the entries.

Basis: `main` compared with the upstream merge base (`4f96610ea`): 824 files changed, 419 of them fork-owned (files that
do not exist upstream). Derived from that diff, the fork-owned file list, the docs under `docs/` and commit subjects. Hook
sites were collected with a regex scan of upstream-owned files and then read by hand. Statements marked *(inferred)* come
from reading code or identifier counts, not from a doc or a run. Statements marked *(not determined)* could not be
established from the repository alone. Features that exist only on the `feat/basalt-port` branch are in section J; they
have no rows because they are not on `main`.

Areas: A. Quantization types and KV types · B. MoE, memory and streaming · C. KV extras and recurrent (GDN) kernels ·
D. Speculative decoding, draft heads, models · E. Server and CLI features · F. CUDA-only knobs · G. CPU · H. Other
backends · I. Loader · J. Branch-only features (`feat/basalt-port`) · K. Build.

---

## A. Quantization types and KV types

Type ids (`ggml/include/ggml.h`): PQ2_0 = 142, PTQ1_0 = 143, PQ1_0 = 144, PQ2_0M = 145 (Prism); TURBO2_0/3_0/4_0 = 240–242
(KV cache only); TQ3_1S = 243, TQ4_1S = 244 (weights); S1_32 = 245; `GGML_TYPE_COUNT` = 246. File types: `MOSTLY_PQ2_0` 128,
`MOSTLY_PTQ1_0` 129, `MOSTLY_PQ1_0` 130 (in `include/llama.h`; `LLAMA_FTYPE_MOSTLY_TQ3_1S` = 240 and TQ4_1S next to it).
Legacy raw ids 45 and 46 normalize to 243 and 244; raw 43 is upstream F8_E4M3; raw 44 is rejected; raw 42 is the upstream
group-64 Q2_0 and group-128 is detected by tensor span (`gguf_normalize_legacy_private_type`,
`gguf_normalize_legacy_q2_0_type42` in `ggml/src/gguf.cpp`).

### turbo-kv-types — TurboQuant KV cache types (TURBO2_0, TURBO3_0, TURBO4_0)
- Hook table rows: 38 required, 2 known-loss.
- Surface: `--cache-type-k` / `--cache-type-v` with the turbo types (registered in the KV type list and `common_parse_kv_cache_type` in `common/arg.cpp`; the exact spellings were not checked for this draft); types above; env `TURBO_LAYER_ADAPTIVE`, `TURBO_WHT`.
- Fork-owned files: `ggml/src/ggml-turbo-quant.c`, `ggml/src/ggml-cuda/turbo-quant.cuh`, `turbo-wht.cu/.cuh`, `src/turbo-rotation-data.h`; test `tests/test-turbo-quant.c`, `tests/test-turbo4-codebook.cpp`.
- Hook sites: `ggml/src/ggml.c` type traits (`[GGML_TYPE_TURBO3_0]`) · `ggml/src/ggml-cpu/ggml-cpu.c` CPU traits (`[GGML_TYPE_TURBO3_0]`, `ggml_vec_dot_dequant_f32`) · `ggml/src/ggml-cuda/ggml-cuda.cu` `ggml_backend_cuda_device_supports_op` `case GGML_OP_SET_ROWS` (TURBO2/3/4) · `ggml/src/ggml-cuda/set-rows.cu` · `ggml/src/ggml-cuda/convert.cu` `ggml_get_to_fp16_cuda` · `ggml/src/ggml-cuda/fattn.cu` `ggml_cuda_fattn_kv_type_supported` and `FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO3_0, TURBO3_0)` (and the TURBO2, Q8_0 and F16 pairs) · `ggml/src/ggml-cuda/fattn-vec*` instances · `src/llama-kv-cache.cpp` `llama_kv_type_is_turbo`, `TURBO_LAYER_ADAPTIVE` · `src/llama-graph.cpp` `llm_graph_context::build_attn_mha` · `common/arg.cpp` `GGML_TYPE_TURBO3_0` in the KV type list.
- Backends: CPU, CUDA (and HIP through the shared CUDA sources) *(inferred for HIP)*. **Not Metal, not Vulkan** (see the convergence ledger row "TurboQuant KV", which lists Metal and Vulkan but only proves CUDA; the code has no turbo type in the Metal or Vulkan KV paths. Only `GGML_OP_TURBO_WHT` exists there).
- Tests: `test-backend-ops` `test_set_rows` TURBO2/3/4 cases; `test-turbo-quant`; `test-turbo4-codebook`; `test-fa-tail`, `test-kv-tail`. Notices GPU fallback? No.
- Engagement: `GGML_SCHED_DEBUG=2` shows `SET_ROWS` / `FLASH_ATTN_EXT` on the CUDA backend; KV buffer size line in the cache init log.
- Doc: `docs/development/bonsai-dspark-turboquant.md`, `docs/development/upstream-convergence-ledger.md`.

### turbo-wht-op — `GGML_OP_TURBO_WHT` (Walsh-Hadamard rotation op for turbo KV)
- Hook table rows: 16 required.
- Surface: op `GGML_OP_TURBO_WHT` (appended last in the op enum), API `ggml_turbo_wht`, env `TURBO_WHT`.
- Fork-owned files: `ggml/src/ggml-cuda/turbo-wht.cu/.cuh`, `ggml/src/ggml-metal/turbo-wht.h`, `ggml/src/ggml-vulkan/vulkan-shaders/turbo_wht.comp`.
- Hook sites: `ggml/include/ggml.h` · `ggml/src/ggml.c` (`ggml_turbo_wht`) · `ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_turbo_wht`) · `ggml/src/ggml-cpu/ggml-cpu.c` · `ggml/src/ggml-cuda/ggml-cuda.cu` `ggml_cuda_compute_forward` and `supports_op` (`GGML_OP_TURBO_WHT`) · `ggml/src/ggml-metal/ggml-metal-device.m` (`case GGML_OP_TURBO_WHT`), `ggml-metal-ops.cpp` (`ggml_metal_op_turbo_wht`), `kernels/misc.metal` (`kernel_turbo_wht`) · `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`pipeline_turbo_wht`, `ggml_vk_turbo_wht`).
- Backends: CPU, CUDA, Metal, Vulkan.
- Tests: `test-backend-ops` `test_turbo_wht` (several group sizes). Notices GPU fallback? Only when run with `-b CUDA0` etc. and compared with the support matrix; not in CI.
- Doc: `docs/development/upstream-convergence-ledger.md`.

### turbo-innerq — InnerQ channel calibration for turbo KV
- Hook table rows: 6 required.
- Surface: env `TURBO_INNERQ`; CUDA tables `d_innerq_*`.
- Fork-owned files: `ggml/src/ggml-cuda/turbo-innerq.cu/.cuh`.
- Hook sites: `ggml/src/ggml-cuda/set-rows.cu` (`turbo_innerq_check_finalize`, `d_innerq_calibrating`, `d_innerq_active`).
- Backends: CUDA. (The pre-2026-08 `innerq_scale` / `turbo_group` code in `src/llama-graph.cpp` is gone; whether CPU applies the InnerQ scale is *(not determined)*.)
- Tests: none found that cover InnerQ. Notices GPU fallback? No.
- Doc: `docs/development/bonsai-dspark-turboquant.md`.

### pq2-0m-kv — PQ2_0M (Prism 2-bit with metadata) used as a KV type
- Hook table rows: 13 required, 1 known-loss.
- Surface: `--cache-type-k/-v pq2_0m`, type id 145.
- Hook sites: `ggml/src/ggml.c`, `ggml/src/ggml-cpu/ggml-cpu.c` (`ggml_vec_dot_pq2_0m_q8_0` in `quants.c`), `ggml/src/ggml-cuda/set-rows.cu` (`quantize_f32_pq2_0m_block` in `cpy-utils.cuh`), `ggml/src/ggml-cuda/fattn-common.cuh` (`vec_dot_fattn_vec_KQ_pq2_0m`, `dequantize_V_pq2_0m`), FA vec instances, `ggml/src/ggml-cuda/ggml-cuda.cu` `supports_op` `SET_ROWS` (`ne[0] % 64` / `% 128` and F32 source), `ggml/src/ggml-metal/ggml-metal-device.m`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (FA, copy), `common/arg.cpp` (`GGML_TYPE_PQ2_0M`).
- Backends: CPU, CUDA, Metal, Vulkan.
- Tests: `test-backend-ops` type lists include PQ2_0M. Notices GPU fallback? No.
- Doc: `docs/development/upstream-prism-convergence.md`.

### tq-weights — TQ3_1S / TQ4_1S weight types (WHT-rotated 4.0 / 5.0 bpw)
- Hook table rows: 41 required, 2 known-loss.
- Surface: `llama-quantize TQ3_1S|TQ4_1S` (`tools/quantize/quantize.cpp`), types 243/244, env (historical, unused since the August 2026 merge) `GGML_TQ_NATIVE`, `GGML_TQ_CONVERT_Q8`.
- Fork-owned files: `ggml/src/ggml-cuda/mmvq-tq.cu`, `mmvq-tq.cuh` (the fused mat-vec kernels, `ggml_cuda_mul_mat_tq4_1s_cublas`, `ggml_cuda_is_tq_weight`), `ggml/src/ggml-vulkan/vulkan-shaders/dequant_tq4_1s.comp`, `mul_mat_vec_tq4_1s.comp` (**not wired**).
- Hook sites: `ggml/src/ggml.c` (`[GGML_TYPE_TQ3_1S]` traits, `ggml_quantize_chunk`) · `ggml/src/ggml-cpu/ggml-cpu.c` (`[GGML_TYPE_TQ3_1S]`, `ggml_vec_dot_tq3_1s_q8_0`, `ggml_vec_dot_tq4_1s_q8_0`) · `ggml/src/ggml-cpu/ops.cpp` (the TQ cases of add, add1, acc, out_prod, set, get_rows, clamp) · `ggml/src/ggml-quants.c` (`ggml_validate_row_data`) · `ggml/src/ggml-cuda/ggml-cuda.cu` (include of `mmvq-tq.cuh`; `ggml_cuda_mul_mat` calls `ggml_cuda_mul_mat_tq` up to 8 columns, `ggml_cuda_mul_mat_tq4_1s_cublas` above for TQ4_1S unless an F32 or BF16 accumulation is requested, else the cuBLAS path; `ggml_cuda_mul_mat_id_needs_sync` and `ggml_cuda_mul_mat_id` keep TQ on the per-expert path; `supports_op` labels for MUL_MAT and MUL_MAT_ID with F32 activations, and GET_ROWS) · `ggml/src/ggml-cuda/mmvq.cu` (`ggml_cuda_should_use_mmvq` refuses TQ through `ggml_cuda_is_tq_weight`) · `ggml/src/ggml-cuda/getrows.cu` (`ggml_cuda_get_rows_switch_src0_type`) · `ggml/src/ggml-cuda/convert.cu` (`k_dequantize_tq4_1s_warp`; the BF16 converters `ggml_get_to_bf16_cuda`, `ggml_get_to_bf16_nc_cuda`) · `ggml/src/gguf.cpp` (`gguf_normalize_legacy_private_type`) · `src/llama-model-loader.cpp` · `src/llama-quant.cpp` (`llama_ftype_get_default_type`) · `tools/quantize/quantize.cpp` · `gguf-py/gguf/constants.py` · `gguf-py/gguf/gguf_reader.py` (`_LEGACY_PRIVATE_TYPES`, the raw ids 45 and 46).
- History: the August 2026 upstream merge dropped the CUDA dispatch, the tests and the `gguf-py` names; they were restored on 2026-12-13 (see "Known losses"). Still missing: Metal and Vulkan kernels (known loss), the load-time Q8_0 conversion (deliberately not restored).
- Backends: CPU, CUDA (and HIP through the shared CUDA sources *(inferred)*). Metal and Vulkan fall back to the CPU through `supports_op` returning false.
- Tests: `test-backend-ops` (MUL_MAT at n 1 to 129, batched, broadcast, permuted, with F32 and BF16 accumulation requests; MUL_MAT_ID, also with one activation row for all experts; GET_ROWS, also batched and through a view; the TQ4_1S grid at Gemma-4 sizes; all with F32 activations), `test-quantize-fns` (round trip and `ggml_quantize_chunk`), `test-gguf`, `gguf-py/tests/test_gguf_reader_validation.py` (the legacy ids). Notices GPU fallback? Yes, on a GPU machine: the GPU gate (`--required-support docs/development/fork-gpu-support.tsv`) lists MUL_MAT, MUL_MAT_ID and GET_ROWS of both types, so a declined case fails. Not in CI (no GPU). The first CUDA run of the gate and of the cases is pending.
- Engagement: `GGML_SCHED_DEBUG=2`: `MUL_MAT` of a TQ weight shows on the CUDA backend; `test-backend-ops support -b CUDA0` shows "yes" for the TQ cases.
- Doc: `docs/development/upstream-convergence-ledger.md` (row "TQ3/TQ4 weights"), `docs/development/pre-convergence-baseline-2026-08-21.md`.

### pq2-0 — Prism PQ2_0 (2.13 bpw, group 128)
- Hook table rows: 39 required.
- Surface: `llama-quantize PQ2_0`, type 142, ftype 128; env `GGML_CUDA_PQ2_J128`, `GGML_CUDA_PQ2_MC_MIN`, `GGML_CUDA_PQ2_SPLITK`, `PQ2_SGEMM`; macro `GGML_CUDA_Q8_1_PQ2` (compile-time); Metal `GGML_METAL_PQ2_*`; SYCL `GGML_SYCL_*` XMX knobs.
- Fork-owned files: `ggml/src/ggml-cuda/mmvq-pq2_0.cuh`, `mmq-pq2-j128.cuh`, `ggml/src/ggml-sycl/pq2_xmx.cpp/.hpp`, `ggml/src/ggml-vulkan/vulkan-shaders/dequant_pq2_0.comp`, `dequant_pq2_0m.comp`; test `tests/test-pq2-row-shapes.cpp`.
- Hook sites: `ggml/src/ggml.c`, `ggml/src/ggml-common.h` (`block_pq2_0`), `ggml/src/ggml-quants.c`, `ggml/src/ggml-cpu/quants.c`, `arch/x86/quants.c`, `arch/x86/repack.cpp` (`ggml_gemv_pq2_0_4x8_q8_0`, `ggml_gemm_pq2_0_4x8_q8_0`), `arch/arm/*`, `llamafile/sgemm.cpp` (`pq2k_sg_dpbusd`, `PQ2_SGEMM`), `ggml/src/ggml-cuda/convert.cu`, `getrows.cu`, `mmq.cu` (`ggml_cuda_mul_mat_q_switch_type`), `mmq.cuh`, `mmq-config-*.cuh` (all arch configs), `mmq-load-tiles.cuh` (`ggml_cuda_mmq_load_tiles_pq2_0`), `mmvq.cu`, `vecdotq.cuh` (`vec_dot_pq2_0_q8_1`), `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_mul_mat_pq2_0_ordered`, `supports_op` MUL_MAT / MUL_MAT_ID / GET_ROWS), `ggml/src/ggml-metal/ggml-metal-device.m`, `ggml-metal-ops.cpp`, `kernels/mul_mv.metal`, `mul_mm.metal`, `ggml/src/ggml-sycl/*` (`mmvq.cpp`, `ggml-sycl.cpp`), `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `src/llama-quant.cpp`, `src/llama-model-loader.cpp`.
- Backends: CPU, CUDA, Metal, SYCL, Vulkan.
- Tests: `test-backend-ops` (type lists include PQ2_0), `test-pq2-row-shapes`, `test-quantize-fns`. Notices GPU fallback? No.
- Engagement: `GGML_CUDA_OP_TIMING` shows `mul_mat_vec_pq2_0` / `mul_mat_q` kernels *(inferred from op names)*; `test-backend-ops support -b CUDA0`.
- Doc: `docs/development/upstream-prism-convergence.md`, `docs/development/ternary-performance-tuning.md`.

### ptq1-0-pq1-0 — Prism ternary PTQ1_0 (1.75 bpw) and PQ1_0
- Hook table rows: 34 required.
- Surface: `llama-quantize PTQ1_0`; types 143/144, ftypes 129/130; env `GGML_CUDA_PTQ1_J128`, `GGML_CUDA_PTQ1_KS`, `GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH`, `GGML_METAL_PTQ1_*`, `GGML_SYCL_PTQ1_*` (many).
- Fork-owned files: `ggml/src/ggml-cuda/mmvq-ptq1_0.cuh`, `ggml/src/ggml-sycl/ptq1-t2.cpp/.hpp`, `ternsycl/*`, `w8a8.cpp/.hpp`, `xe2-dpas.hpp`, `ggml/src/ggml-vulkan/vulkan-shaders/ptq1_0.glsl`, `dequant_ptq1_0.comp`, `mul_mat_vec_ptq1_0.comp`, `mul_mat_vecq_ptq1_0.comp`; tests `tests/test-ptq1_0-element-map.cpp`, `test-ptq1_0-cuda-dot.cpp`.
- Hook sites: `ggml/src/ggml.c`, `ggml-common.h`, `ggml-quants.c`, `ggml-cpu/quants.c`, `arch/*/quants.c`, `ggml/src/ggml-cuda/common.cuh` (`ptq1_0_trit`), `convert.cu` (`dequantize_block_ptq1_0`), `getrows.cu`, `mmq.cu` (`ggml_cuda_should_use_mmq`), `mmq.cuh`, `mmq-load-tiles.cuh`, `mmvq.cu`, `vecdotq.cuh` (`vec_dot_ptq1_0_q8_1`), `ggml-cuda.cu` (`supports_op` MUL_MAT_ID and GET_ROWS), Metal (`ggml-metal-device.cpp` `ggml_metal_ptq1_multicol_enabled`, `ggml-metal-ops.cpp`), SYCL (`ggml-sycl.cpp` `ggml_sycl_try_ptq1_multi`, `reorder_qw_ptq1_0`), Vulkan (`ggml-vulkan.cpp`), `src/llama-quant.cpp`, `src/llama-model-loader.cpp`.
- Backends: CPU, CUDA, Metal, SYCL, Vulkan (PQ1_0: CPU, CUDA, Metal, Vulkan, a few SYCL files).
- Tests: `test-backend-ops` type lists, `test-ptq1_0-element-map`, `test-ptq1_0-cuda-dot`. Notices GPU fallback? No (and `test-ptq1_0-cuda-dot` is skipped without a device).
- Doc: `docs/development/upstream-prism-convergence.md`.

### s1-32 — S1_32 binary-factor type (sign bits with scale; carrier for factored experts)
- Hook table rows: 18 required.
- Surface: type 245, env `GGML_S1_32_DOT` (CPU kernel mode), `GGML_CUDA_S1_32_MMQ`, `GGML_CUDA_S1_32_STREAM_K`.
- Hook sites: `ggml/src/ggml.c` (`[GGML_TYPE_S1_32]`) · `ggml-cpu/ggml-cpu.c` (`ggml_backend_cpu_set_s1_32_dot_mode`, traits) · `ggml-cpu/quants.c`, `arch/x86/quants.c` (`ggml_vec_dot_s1_32_q8_0`, `_f32`) · `ggml-quants.c` (`quantize_s1_32`) · `ggml/src/ggml-cuda/mmq.cu` (`GGML_CUDA_S1_32_MMQ`), `mmq.cuh`, `mmq-config-ampere.cuh`, `mmq-load-tiles.cuh` (`ggml_cuda_mmq_load_tiles_s1_32`), `mmvq.cu`, `getrows.cu`, `convert.cu`, `vecdotq.cuh`, `ggml-cuda.cu` (`supports_op`; the env `GGML_CUDA_S1_32_MMQ` is read in `mmq.cu`, `ggml-cuda.cu` only names it in a comment) · Metal `supports_op` (`ggml-metal-device.m`), SYCL and Vulkan `supports_op` · `src/llama-model.cpp` (`check_factor_bank_types`) · `src/llama-quant.cpp` (`tensor_allows_quantization`: skipped by the quantizer).
- Backends: CPU, CUDA, SYCL and Vulkan are listed in `supports_op`, Metal `supports_op` mentions the type *(whether those backends have a real kernel rather than a CPU fallback is not determined)*.
- Tests: `test-s1-32`, `test-factored-experts`, `test-packed-experts`, `test-backend-ops` (many `mul_mat`, `mul_mat_id`, `get_rows` cases for S1_32). Notices GPU fallback? Only with a GPU run of `test-backend-ops` compared with a support snapshot.
- Doc: `docs/development/packed-factor-experts.md`.

### factored-experts — packed / factored expert tensors (U and V banks plus scales)
- Hook table rows: 12 required.
- Surface: GGUF tensors `LLM_TENSOR_FFN_{DOWN,GATE_UP}_EXPS_{U,V}` and their `_SCALE` tensors (`src/llama-arch.cpp` / `.h`); `TENSOR_NO_SCALE`; per-model loaders.
- Fork-owned files: `src/llama-factored.h`; tests `tests/test-factored-experts.cpp`, `test-factored-model.cpp`, `test-packed-experts.cpp`.
- Hook sites: `src/llama-arch.cpp` / `.h` (tensor ids and names) · `src/llama-model.cpp` (`llama_model_base::create_tensor_factored_exps`, `create_tensor_factored_ffn`) · `src/llama-model-loader.cpp` / `.h` (`TENSOR_NO_SCALE`, `lazy_read::add_streamed`) · models that call the loaders: `src/models/granite-moe.cpp`, `olmoe.cpp`, `qwen35.cpp`, `qwen35moe.cpp`, `qwen4exp.cpp` (`create_tensor_factored_exps` / `create_tensor_factored_ffn`; `build_factored_ffn` in `qwen35.cpp`).
- Backends: backend-independent graph code; the S1_32 kernels above supply the math.
- Tests: as above. `test-factored-experts` prints "not supported, skipped" for any node a backend refuses and continues. Notices GPU fallback? No (it reports a skip).
- Doc: `docs/development/packed-factor-experts.md`.

### fwht-prism — fused FWHT activation rotation for Prism types
- Hook table rows: 11 required.
- Surface: env `GGML_CUDA_FWHT_FUSION`, `GGML_CUDA_FWHT_FUSION_PQ2`, `GGML_CUDA_FWHT_MMQ`, `GGML_CUDA_FWHT_MMQ_GLU`, `GGML_CUDA_FWHT_NT`, `GGML_CUDA_FWHT_LEGACY`, `GGML_CUDA_NORM_FWHT_FUSION`, `GGML_CUDA_NORM_FWHT_Q8`.
- Fork-owned files: none dedicated (code lives in upstream-named files).
- Hook sites: `ggml/src/ggml-cuda/fusion.cu` (`ggml_cuda_try_fwht_q8`, `ggml_cuda_try_glu_fwht_mmq`, `ggml_cuda_hadamard_feeds_ptq1`, `ggml_cuda_fwht_q8_find_uses`) · `fusion.cuh` · `fwht.cu` / `fwht.cuh` (`ggml_cuda_op_fwht_signed`) · `ggml-cuda.cu` `ggml_cuda_graph_evaluate_and_capture` (calls `ggml_cuda_try_fwht_q8`, `ggml_cuda_try_glu_fwht_mmq`) · `mmq.cu`, `mmvq.cu`, `quantize.cu` (`fwht_quantize_q8_1`), `norm.cu` (`ggml_cuda_op_add_rms_norm_fwht_fused`) · `src/llama-context.cpp` (`llama_verify_hadamard_graph`).
- Backends: CUDA.
- Tests: `tests/test-prism-hadamard-skip.cpp`. Notices GPU fallback? No.
- Doc: `docs/development/hadamard-tied-output.md`; the env knobs have no doc on `main` *(not documented)*.

### mmq-iq1-m — IQ1_M MMQ path
- Hook table rows: 4 required.
- Hook sites: `ggml/src/ggml-cuda/mmq.cu` (`ggml_cuda_mul_mat_q_switch_type`), `mmq.cuh` (`VDR_IQ1_M_Q8_1_MMQ`), `mmq-load-tiles.cuh` (`ggml_cuda_mmq_load_tiles_iq1_m`), `mmq-config-ampere.cuh`, `vecdotq.cuh`, and `ggml/src/ggml-cuda/template-instances/mmq-instance-iq1_m.cu`.
- Backends: CUDA. Tests: `test-backend-ops` MUL_MAT with IQ1_M (upstream type lists). Notices GPU fallback? No. Doc: `docs/development/upstream-prism-convergence.md` *(inferred: the feature came with the Prism lineage)*.

### hopper-q1 — Q1 mat-mul on Hopper
- Hook table rows: 2 required.
- Surface: env `GGML_HOPPER_Q1_DISABLE`.
- Fork-owned files: `ggml/src/ggml-cuda/mmq-hopper-q1.cu`.
- Hook sites: `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_mul_mat_q1_hopper` in `ggml_cuda_mul_mat`, `ggml_cuda_mul_mat_cublas`).
- Backends: CUDA (Hopper only *(inferred from the name)*). Tests: none found. Notices GPU fallback? No. Doc: not documented.

### ggml-type-gguf-normalize — GGUF type id normalization and the type count
- Hook table rows: 5 required.
- Hook sites: `ggml/src/gguf.cpp` (`gguf_normalize_legacy_private_type`, `gguf_normalize_legacy_q2_0_type42`, `gguf_init_from_reader`) · `ggml/src/ggml.c` (`GGML_TYPE_COUNT` guards) · `ggml/src/ggml-quants.c` (`ggml_validate_row_data`) · `ggml/src/ggml-rpc/ggml-rpc.cpp` (`rpc_server::deserialize_tensor`, `GGML_TYPE_COUNT`) · `tools/quantize/quantize.cpp` (`parse_ggml_type`) · `src/llama-quant.cpp` · `tools/llama-bench/llama-bench.cpp`.
- `gguf-py/gguf/constants.py` carries PQ2_0 (142), PTQ1_0 (143), PQ1_0 (144) and S1_32 (245) and their file types. It has **no** TQ3_1S, TQ4_1S, TURBO or PQ2_0M constant (known loss, see "Known losses").
- Tests: `test-gguf` (TQ3_1S mentions), `test-quantize-fns`. Notices GPU fallback? n/a. Doc: `AGENTS.md` (type id policy).

---

## B. MoE, memory and streaming

### moe-cache — GPU expert cache for host-resident MoE experts (upstream base, fork extensions)
- Hook table rows: 14 required.
- The cache itself (`src/llama-moe-cache.cpp` / `.h`, `docs/moe-cache.md`, `--moe-cache-mib`, `--moe-cache-cpu-share`) exists upstream; the fork extends it (profiles, hosted op, prefill streaming, Basalt calls). Identifier counts, merge base → `main`: `moe_cache_size` 21 → 23, `moe_cache_cpu_share` 9 → 9, `moe_cache_profile` 0 → 8, `llama_moe_profile` 0 → 31, `moe_host_op` 0 → 10, `moe_stream` 0 → 10, `ggml_moe_host` 0 → 20.
- Surface: `--moe-cache-mib`, `--moe-cache-cpu-share` (upstream), `--moe-cache-profile`, `--moe-cache-profile-save` (fork); env `LLAMA_ARG_MOE_CACHE_PROFILE`, `LLAMA_ARG_MOE_CACHE_PROFILE_SAVE`; `GGML_SCHED_PREFETCH_EXPERTS`.
- Fork-owned files: `common/expert-profile.cpp` / `.h`, `src/llama-moe-profile.cpp` / `.h`, `src/llama-moe-host.cpp` / `.h`. (`src/llama-moe-cache.cpp` is upstream-owned and carries fork code, so it is a hook file.)
- Hook sites: `common/arg.cpp` (`moe_cache_size`) · `common/common.cpp` · `common/common.h` · `common/speculative.cpp` (`common_base_params_to_speculative`) · `include/llama.h` (`moe_cache_size`, `moe_cache_cpu_share`, `moe_cache_profile`) · `src/llama-context.cpp` (`llama_context::llama_context`, `sched_copy_experts`, `graph_compute`, 32 mentions) · `src/llama-context.h` · `src/llama-cparams.h` · `src/llama-graph.cpp` (`llm_graph_context::build_moe_ffn`, `build_lora_mm_id`) · `src/llama-graph.h`.
- Backends: any GPU backend that can host the cache; the scheduler path is generic *(inferred)*; CUDA is the exercised one.
- Tests: `tests/test-moe-profile.cpp`, `tests/test-expert-profile.cpp`. Notices GPU fallback? No.
- Engagement: log lines `llama_moe_cache: <tag>: hits = …, misses = …, hit rate = …` (printed at context teardown), `llama_moe_cache: warm-up …`, `llama_moe_cache: direct I/O …`.
- Doc: `docs/moe-cache.md`.

### moe-host-op — `GGML_OP_MOE_HOST` (hosted MoE op: publish / gather experts)
- Hook table rows: 15 required.
- Surface: `--moe-host-op`, env `LLAMA_ARG_MOE_HOST_OP`; API `ggml_moe_host_publish`, `ggml_moe_host_gather`, `struct ggml_moe_host`.
- Fork-owned files: `ggml/src/ggml-cuda/moe-host.cu` / `.cuh`, `src/llama-moe-host.cpp` / `.h`.
- Hook sites: `ggml/include/ggml.h` (`ggml_moe_host_*`) · `ggml/src/ggml.c` (`ggml_moe_host_stream_impl`) · `ggml/src/ggml-impl.h` (`ggml_get_moe_host_params`) · `ggml/src/ggml-cpu/ggml-cpu.c` (`GGML_OP_MOE_HOST` in `ggml_compute_forward` and `ggml_get_n_tasks`) · `ggml/src/ggml-cpu/ggml-cpu.cpp` `ggml_backend_cpu_device_supports_op` (`GGML_OP_MOE_HOST`: CPU refuses it) · `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_compute_forward`, `ggml_backend_cuda_device_supports_op`, `ggml_cuda_graph_check_compability`) · `src/llama-moe-cache.cpp` (`build_lookup`, `build_experts`) · `common/arg.cpp`, `common/common.cpp`, `include/llama.h`, `src/llama-context.cpp`, `src/llama-cparams.h`.
- Backends: CUDA (CPU explicitly does not support it).
- Tests: `tests/test-moe-host.cpp` (asserts the CPU refuses the ops and that the device supports them when one exists; **it is the only existing test that would notice a lost CUDA `supports_op` branch, and only on a GPU**).
- Engagement: log `llama_moe_cache: hosted MoE admissions: N batches, … on a second stream`.
- Doc: `docs/moe-cache.md`, `docs/development/basalt-port.md`.

### moe-stream — prefill streaming of experts on a second stream
- Hook table rows: 10 required.
- Surface: `--moe-stream`, env `LLAMA_ARG_MOE_STREAM`; `GGML_MOE_HOST_STREAM_RECORD/WAIT/RECORDED`; ggml API `ggml_moe_host_stream_wait`, `ggml_moe_host_stream_done`.
- Hook sites: `ggml/include/ggml.h` (`GGML_MOE_HOST_STREAM_*`) · `ggml/src/ggml.c` · `ggml/src/ggml-impl.h` · `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_graph_check_compability`: `GGML_MOE_HOST_STREAM_WAIT_OP`, `..._DONE_OP`) · `src/llama-moe-cache.cpp` (`llama_moe_cache::stream_begin`) · `src/llama-context.cpp` (`llama_context::llama_context` sets `cparams.moe_stream`) · `common/arg.cpp`, `include/llama.h`, `src/llama-cparams.h`.
- Backends: CUDA. Tests: `tests/test-moe-host.cpp` (skips with "prefill streaming needs device events" when absent). Notices GPU fallback? Only on a GPU.
- Engagement: log `llama_moe_cache: prefill streaming: N graphs, … ring lends, … GiB uploaded`.
- Doc: `docs/development/spec-auto-and-stream-prefetch.md`, `docs/moe-cache.md`.

### moe-profile — expert profiles (record and replay)
- Hook table rows: 6 required.
- Surface: `--moe-cache-profile`, `--moe-cache-profile-save`.
- Hook sites: `src/llama-moe-cache.cpp` (`llama_moe_profile_parse`, `llama_moe_profile_kind`) · `common/arg.cpp`, `common/common.cpp`, `common/speculative.cpp`, `include/llama.h`, `src/llama-context.cpp`.
- Tests: `tests/test-moe-profile.cpp`, `tests/test-expert-profile.cpp`. Notices GPU fallback? n/a (CPU logic). Doc: `docs/moe-cache.md`.

### moe-weighted-reduce — fused MoE weighted reduction (and expert-parallel fusion)
- Hook table rows: 5 required.
- Surface: env `GGML_CUDA_MOE_REDUCE_DISABLE`, `GGML_CUDA_MOE_REDUCE_DEBUG`, `GGML_CUDA_MOE_EP_FUSION`, `GGML_CUDA_MOE_EP_VERIFY`.
- Fork-owned files: `ggml/src/ggml-cuda/moe-reduce.cu` / `.cuh`.
- Hook sites: `ggml/src/ggml-cuda/fusion.cu` (`ggml_cuda_try_fuse`, `ggml_cuda_should_fuse_moe_weighted_reduce`, `ggml_cuda_match_moe_weighted_reduction`, `ggml_cuda_moe_ep_verify_mode`).
- Backends: CUDA. Tests: `tests/test-moe-weighted-reduce.cpp` (runs on a device when present). Notices GPU fallback? Only on a GPU.
- Doc: `docs/development/upstream-convergence-2026-12.md` ("fusions re-applied in `fusion.cu`").

### mul-gathered — gathered mul fusion
- Hook table rows: 4 required.
- Surface: env `GGML_CUDA_MUL_GATHERED`; proc-address stats `ggml_backend_cuda_mul_gathered_stats` / `_reset`.
- Fork-owned files: `ggml/src/ggml-cuda/mul-gathered.cu` / `.cuh`.
- Hook sites: `ggml/src/ggml-cuda/fusion.cu` (`ggml_cuda_try_fuse_mul_gathered`) · `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_backend_cuda_reg_get_proc_address`, `ggml_backend_cuda_graph_compute`, `ggml_cuda_mul_gathered_graph_begin`).
- Backends: CUDA. Tests: none found by name. Doc: none *(not documented)*.

### expert-prefetch — scheduler expert upload prefetch
- Hook table rows: 4 required.
- Surface: env `GGML_SCHED_PREFETCH_EXPERTS`.
- Hook sites: `ggml/src/ggml-backend.cpp` (`ggml_backend_sched_prefetch_init`, `ggml_backend_sched_prefetch_disable`, `ggml_backend_sched_new`).
- Backends: any backend scheduled through `ggml_backend_sched`. Tests: `tests/test-backend-sched.cpp` exists for the scheduler in general; none names this env *(not determined)*. Doc: `AGENTS.md`, `README.md`, `docs/development/launcher-config-ui.md`.

### host-register — pinned registration of host model memory
- Hook table rows: 5 required.
- Surface: env `GGML_CUDA_REGISTER_HOST`.
- Hook sites: `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_register_host_enabled`, `ggml_backend_cuda_register_host_buffer`, `..._unregister_host_buffer`, proc addresses in `ggml_backend_cuda_reg_get_proc_address`) · `src/llama-model-loader.cpp` (`llama_model_loader::load_all_data`, calls `ggml_backend_register_host_buffer`).
- Backends: CUDA (the SYCL source only lists the two names in a comment). Tests: none found. Doc: `AGENTS.md`, `README.md`.

### lazy-stream — lazy weight streaming (`--lazy-mode` is upstream; `--lazy-cache-mib`, `--lazy-stats` and the stream layer are fork additions)
- Hook table rows: 10 required.
- Surface: `--lazy-cache-mib`, `--lazy-stats` (fork), `--lazy-mode` / `lazy_mode` (upstream, 28 → 32 mentions); env `LLAMA_ARG_LAZY_CACHE_MIB`, `LLAMA_ARG_LAZY_STATS`, `LLAMA_LAZY_STREAM_PREFETCH`, `LLAMA_LAZY_STREAM_THREADS`; `llama-bench` takes a lazy-mode column.
- Fork-owned files: `src/llama-tensor-stream.cpp` / `.h`.
- Hook sites: `src/llama-model.cpp` (`llama_model_base::load_tensors`, `llama_model::stream_of`) · `src/llama-model.h` (`llama_tensor_stream`, `prefetch_streamed`) · `src/llama-model-loader.cpp` (`lazy_read::add_streamed`) · `src/llama-context.cpp` (`llama_context::process_ubatch`: `prefetch_streamed`, `get_ubatch_next`) · `src/llama-memory.h`, `src/llama-memory-hybrid.cpp` / `.h`, `src/llama-kv-cache.cpp` / `.h` (`get_ubatch_next`) · `src/llama.cpp` (`llama_model_load`) · `src/models/models.h`, `src/models/qwen4exp.cpp` (`prefetch_streamed`) · `common/arg.cpp`, `common/common.cpp`, `include/llama.h` · `tools/llama-bench/llama-bench.cpp`.
- Backends: backend-independent *(inferred)*. Tests: `tests/test-lazy-stream.cpp`, `tests/test-tensor-stream.cpp`. Notices GPU fallback? n/a.
- Engagement: log `tensor … lazy read enabled`, `lazy mode stream: the other weights are loaded into memory, not mapped`.
- Doc: `docs/development/lazy-stream.md`.

---

## C. KV extras and recurrent (GDN) kernels

### kv-tail — exact tail (full-precision newest and first positions) for quantized KV
- Hook table rows: 14 required.
- Surface: `--kv-tail`, `--kv-tail-reserve`; env `LLAMA_ARG_KV_TAIL`, `LLAMA_ARG_KV_TAIL_RESERVE`, `GGML_CUDA_TAIL_FUSION`, `GGML_CUDA_TAIL_VERIFY`; ggml API `ggml_flash_attn_ext_add_tail` (tail stored in `src[8]`, `src[9]`).
- Hook sites: `ggml/include/ggml.h` (`ggml_flash_attn_ext_add_tail`, `n_tail`) · `ggml/src/ggml.c` · `ggml/src/ggml-backend.cpp` (`ggml_backend_dev_supports_op`: `ggml_flash_attn_ext_has_tail` refuses the op on every backend that does not claim it) · `ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_flash_attn_ext_f16_one_chunk`) · `ggml/src/ggml-cuda/fattn.cu` (`ggml_cuda_flash_attn_ext_tail_supported`, `ggml_cuda_fattn_tail_body_op`) · `fusion.cu`, `fusion.cuh` (`ggml_cuda_tail_verify_pending`, `ggml_cuda_tail_verify_entry`) · `norm.cu` (`ggml_cuda_op_tail_verify_cmp`) · `ggml-cuda.cu` (`ggml_cuda_graph_evaluate_and_capture`: `ggml_cuda_tail_verify_*`) · `src/llama-graph.cpp` (`build_attn_mha`) · `src/llama-kv-cache.cpp` / `.h` (`llama_kv_cache::tail_enable`, `llama_kv_tail_row_exact`) · `src/llama-memory-hybrid-idx.cpp` · `src/llama-context.cpp` / `llama-cparams.h` / `include/llama.h` · `common/arg.cpp`.
- Backends: CPU and CUDA *(Metal/Vulkan: `supports_op` for FLASH_ATTN_EXT with a tail is not determined)*.
- Tests: `tests/test-kv-tail.cpp` (`--gpu` for the device path), `tests/test-fa-tail.cpp` (CTest label `main backend`). Notices GPU fallback? Only with `--gpu`, which CI never passes.
- Engagement: log lines `exact tail: newest N and first M positions … reserve …`, `KV tail buffer size`, `kv tail misses = …`.
- Doc: `docs/development/kv-exact-tail.md`.

### kv-mean-center — mean-centred KV quantization
- Hook table rows: 3 required.
- Surface: `--kv-mean-center`, `LLAMA_ARG_KV_MEAN_CENTER`; tool `tools/kv-mean-center`.
- Fork-owned files: `common/kv-mean-center.cpp` / `.h`, `tools/kv-mean-center/*`.
- Hook sites: `src/llama-kv-cache.cpp` (`llama_kv_cache::load_kv_mean_center`) · `common/arg.cpp`, `common/common.cpp`, `common/common.h`, `common/speculative.cpp`.
- Tests: `tests/test-kv-mean-center.cpp`. Doc: `docs/kv-mean-center.md`.

### gdn-rollback-replay — GDN state rollback by replay (`GGML_OP_GATED_DELTA_NET_REPLAY`)
- Hook table rows: 13 required.
- Surface: op `GGML_OP_GATED_DELTA_NET_REPLAY`, APIs `ggml_gated_delta_net_replay`, `ggml_gated_delta_net_rows`, `ggml_gated_delta_net_set_raw_gates`; env `GGML_GDN_RAW_GATES_DISABLE`.
- Hook sites: `ggml/include/ggml.h` · `ggml/src/ggml.c` (`ggml_gated_delta_net_impl`) · `ggml/src/ggml-impl.h` (`ggml_gated_delta_net_is_rows`, `ggml_gated_delta_net_has_replay`) · `ggml/src/ggml-cpu/ggml-cpu.c` (`case GGML_OP_GATED_DELTA_NET_REPLAY` in `ggml_compute_forward`, `ggml_get_n_tasks`) · `ggml/src/ggml-cpu/ops.cpp` · `ggml/src/ggml-cuda/gated_delta_net.cu` (`gdn_activate_raw_gates`) · `ggml/src/ggml-cuda/ggml-cuda.cu` `supports_op` (`GGML_OP_GATED_DELTA_NET`: refuses rows variants it cannot run) · `ggml/src/ggml-metal/ggml-metal-device.m` (refuses rows) · `ggml/src/ggml-sycl/ggml-sycl.cpp` (`ggml_sycl_try_gdn_replay_fusion`) · `ggml/src/ggml-vulkan/ggml-vulkan.cpp` · `src/models/delta-net-base.cpp` (`ggml_gated_delta_net_set_raw_gates`, `rep_n`) · `src/models/qwen35.cpp` (`GGML_GDN_RAW_GATES_DISABLE`) · `src/llama-graph.h`.
- Backends: CPU, CUDA, SYCL (SYCL runs the replay ops through a fused path or on the CPU, per the 2026-12 doc). Metal and Vulkan refuse the rows variants and fall back; the Metal raw-gate/rows variants were dropped on purpose.
- Tests: `tests/test-recurrent-state-rollback.cpp`, `tests/test-gdn-conv-fusion.cpp` (skips without CUDA). Notices GPU fallback? No.
- Doc: `docs/development/cuda-gdn-verify.md`, `docs/development/upstream-convergence-2026-12.md`.

### gdn-l8-kernels — CUDA GDN verify/replay kernels (L8 family)
- Hook table rows: 3 required.
- Surface: env `GGML_CUDA_GDN_L8`, `GGML_CUDA_GDN_L8P`, `GGML_CUDA_GDN_L8P_SAB`, `GGML_CUDA_GDN_MMA`, `GGML_CUDA_GDN_REPLAY_SPLIT`, `GGML_CUDA_GDN_XCHECK`.
- Fork-owned files: `ggml/src/ggml-cuda/gated_delta_net_l8.cuh`, `gated_delta_net_l8p.cuh`.
- Hook sites: `ggml/src/ggml-cuda/gated_delta_net.cu` (`launch_gdn_l8p`, `launch_gated_delta_net_rep`; 35 mentions). Note: the L8V verify variant is documented as unreachable after the 2026-12 merge.
- Backends: CUDA. Tests: `test-gdn-conv-fusion` (partially). Doc: `docs/development/cuda-gdn-verify.md`.

### gdn-conv-chain — conv + GDN fusion chain
- Hook table rows: 6 required.
- Surface: env `GGML_CUDA_GDN_FUSION`, `GGML_CUDA_GDN_GATHER_FUSION`; `GGML_SYCL_CONV_CHAIN` on SYCL.
- Hook sites: `ggml/src/ggml-cuda/fusion.cu` (`ggml_cuda_try_gdn_conv_fused`, `ggml_cuda_try_gdn_conv_gather_skip`, `ggml_cuda_gdn_conv_match`) · `fusion.cuh` · `ssm-conv.cu` / `.cuh` (`ggml_cuda_ssm_conv_gdn_fused`) · `ggml-cuda.cu` (`ggml_cuda_graph_evaluate_and_capture` calls both).
- Backends: CUDA, SYCL. Tests: `tests/test-gdn-conv-fusion.cpp` (prints "no CUDA device: skipped" and passes without one). Notices GPU fallback? Only on a GPU. Doc: `docs/development/upstream-convergence-2026-12.md`.

---

## D. Speculative decoding, draft heads, models

Several of these are upstream features that the fork extends. Where the base is upstream, only the fork's additions are
listed. The exact boundary is *(inferred)* from identifier counts at the merge base and on `main`.

### spec-auto — adaptive speculative draft length ("spec-draft-auto")
- Hook table rows: 5 required.
- Surface: `--spec-draft-auto`, `--no-spec-draft-auto`, `--spec-draft-auto-max`, `--spec-draft-depth-max`, `--spec-draft-window`; env `LLAMA_ARG_SPEC_DRAFT_AUTO`, `..._AUTO_MAX`, `..._DEPTH_MAX`, `..._WINDOW`, `LLAMA_SPEC_DRAFT_WINDOW_REBUILD`.
- Fork-owned files: `common/speculative-auto.cpp` / `.h`.
- Hook sites: `tools/server/server-context.cpp` (`spec_auto*` state, `server_sample_and_accept_synth`) · `common/arg.cpp`; the controller itself is the fork-owned `common/speculative-auto.cpp` (`common/speculative.cpp` has no hook for it).
- Backends: backend-independent. Tests: `tests/test-spec-auto.cpp`. Doc: `docs/development/spec-auto-and-stream-prefetch.md`.

### dspark — DSpark draft head (Markov head, log-SNR conditioning)
- Hook table rows: 7 required.
- Base is upstream (`src/models/dspark.cpp`, `dflash.cpp`). Fork additions: `LLM_ARCH_DSPARK`, `LLAMA_DSPARK_MARKOV_BLAS` / `_CUDA` / `_METAL` CMake options, `dspark_head_source`, DSpark env `LLAMA_DSPARK_*` (`RUNTIME`, `SHARED_HEAD`, `GREEDY_IDS`, `REUSE_MASK`, `CORRECTION_PREFIX`, `BALANCED_OUTPUT`, `SNR_TWO_ROWS`), `DSPARK_*` evaluation envs.
- Fork-owned files: `common/dspark-markov.cu` / `.h`, `dspark-markov-metal.h` / `.mm`, `src/models/dspark-prism.cpp`, `conversion/dspark.py`, `gguf-py/gguf/scripts/gguf_dspark_to_dflash.py`.
- Hook sites: `CMakeLists.txt`, `common/CMakeLists.txt` · `common/arg.cpp`, `common/common.h`, `common/speculative.cpp` (`common_speculative_model_is_dspark`) · `include/llama.h` · `src/llama-arch.cpp` / `.h` (`LLM_TENSOR_DSPARK_*`, `LLM_KV_DSPARK_*`) · `src/llama-context.cpp` (`set_dspark_ctx`) · `src/llama-graph.cpp` / `.h` · `src/llama-hparams.h` · `src/llama-model.cpp` / `.h` (`llama_model_dspark_get_meta`) · `src/models/dflash.cpp`, `dspark.cpp` · `conversion/*.py`.
- Backends: CPU, CUDA, Metal for the Markov head (`dspark-markov`).
- Tests: `tests/test-dspark-forward.cpp`, `-legacy`, `-logsnr-meta`, `-loop`, `-draft-cap`, `-real-eval`, `tests/gen-tiny-dspark.py`. Doc: `docs/development/bonsai-dspark-turboquant.md`.

### dflash2-dfly — DFlash2 / DFly draft heads
- Hook table rows: 3 required.
- Base is upstream (`src/models/dflash2.cpp`, `dflash.cpp`). Fork additions: `LLM_TENSOR_DFLY_*`, env `LLAMA_DFLASH2_BEAM_WIDTH`, `LLAMA_DFLASH2_LOOKUP`, `LLAMA_DFLY_NO_CHAIN`, `LLAMA_DFLASH_LOOKUP`; converters.
- Fork-owned files: `gguf-py/gguf/scripts/gguf_dflash2_pack.py`.
- Hook sites: `src/llama-arch.cpp` / `.h` (`LLM_TENSOR_DFLY_LAYER_FUSION`) · `common/speculative.cpp` (`dflash2_rng`, `spec_retune`) · `ggml/src/ggml-cuda/top-k.cu` (`ggml_cuda_op_top_k`) · `src/models/dflash.cpp`, `dflash2.cpp` · `conversion/qwen.py`.
- Tests: `tests/test-dfly-fusion.cpp`, `tests/gen-tiny-dfly.py`, `tests/test_dflash2_pack.py`.

### mtp-nextn — MTP / NextN draft heads and the MTP chain
- Hook table rows: 7 required.
- Base is upstream (`LLAMA_CONTEXT_TYPE_MTP`, `LLM_TENSOR_NEXTN_*`, per-model `graph_mtp`). Fork additions: `LLAMA_MTP_*` env (`CHAIN`, `CHAIN_GPU_EMBD`, `CHAIN_TIGHT`, `DRAFT_HEAD_OFF`, `DRAFT_LOG`, `DRAFT_TIMING`, `EAGER_CATCHUP`, `KV_ONLY`, `PREFILL_LEAN`), `tools/mtp-export`, `MTP.md`, `NEXTN.md`; the draft-vocab trim (`d2t`) for Qwen MTP.
- Hook sites: `src/llama-context.cpp` (`llama_context::decode`, `mtp_chain_support`, `h_nextn_dev_alloc`, `get_embeddings_nextn_gen_data`) · `src/llama-batch.cpp` / `.h` · `src/llama-graph.h` · `src/models/qwen35.cpp` (`graph_mtp::build_chain`) · `common/speculative.cpp` (`common_mtp_draft_log`, `op_offload = false` for the draft context) · `tools/imatrix/imatrix.cpp` (`nextn_collector_init`) · `tools/server/server-context.cpp`.
- Log lines: `MTP chain graph (N steps …)`, `MTP chain: N draft-vocab token_embd rows …`, `QWEN MTP using d2t draft-vocab trim`.
- Tests: `tests/test-speculative-mtp.cpp`, `tests/test-mtp-nextn-rows.cpp`, `tests/test-mtp-catchup-batch.cpp`, `tests/test-draft-target-positions.cpp`. Doc: `MTP.md`, `NEXTN.md`, `docs/development/mtp-cpumoe-vision-fixes.md`, `docs/development/mtp-mmproj-textonly-fix.md`.

### gemma4-assistant — Gemma 4 assistant draft architecture
- Hook table rows: 4 required.
- Surface: `LLM_ARCH_GEMMA4_ASSISTANT`, `LLM_KV_GEMMA4_ASSISTANT_*` (centroid keys), `LLM_TENSOR_MTP_*`.
- Hook sites: `src/llama-arch.cpp` / `.h` · `src/llama-context.cpp` (`llama_draft_owns_target_positions`) · `src/llama-model.cpp` · `src/llama-model-loader.cpp` · `common/speculative.cpp` (`common_speculative_types_from_gguf`) · `src/models/gemma4-assistant.cpp`.
- Doc: `docs/development/gemma4-assistant-tensor-inventory.md`. Tests: none named for it *(not determined)*.

### media-aware-spec — speculative decoding with image/audio chunks
- Hook table rows: 5 required.
- Hook sites: `common/speculative.cpp` (`common_speculative_begin_request`, `has_media`, `media_request`) · `common/speculative.h` · `tools/server/server-context.cpp` · `tools/server/server-common.h` · `tools/server/server-decision.cpp` / `.h` · `common/chat.cpp` (`media_marker`).
- Fork-owned file: `tools/server/server-spec-state.h`. Tests: `tests/test-server-spec-state.cpp`. Doc: `docs/development/media-aware-speculative-decoding.md`.

### vision-ctx-shift — context shift with vision tokens
- Hook table rows: 3 required.
- Hook sites: `src/llama-kv-cache.cpp` and the sibling `get_can_shift` overrides (`llama-kv-cache-iswa/-dsa/-dsa-iswa/-dsv4/-msa.cpp`, `llama-memory-hybrid*.cpp`, `llama-memory-recurrent.cpp`) · `src/llama-memory.h` · `tools/server/server-context.cpp` (reprefill) · `tools/mtmd/mtmd.cpp` / `.h`.
- Tests: `tools/server/tests/unit/test_ctx_shift_vision.py`. Doc: `docs/development/context-shift-with-vision.md`.

### qwen4exp — Qwen4 expert architecture (upstream arch, fork extensions)
- Hook table rows: 3 required.
- Base arch is upstream (`LLM_ARCH_QWEN4EXP`, 22 mentions at the merge base). Fork adds: `src/models/qwen4exp.cpp` extensions (`prefetch_streamed`, MTP graph), `conversion/qwen4exp.py`, `docs/development/qwen4-35b-a3b.md`, MoE-cache hooks for the arch (`src/llama-moe-cache.cpp`).
- Tests: `tests/test-qwen35-merged-qkv-gate.cpp` (Qwen35 family). Doc: `docs/development/qwen4-35b-a3b.md`.

### loop-adapters — looped layers (n_loops)
- Hook table rows: none (see "What the check does not catch").
- On `main` there is **no fork-specific loop-adapter code**: `n_loops` / loop identifiers occur the same number of times at the merge base and on `main` (`src/models/nanbeige.cpp`, `conversion/nanbeige.py`), so the loop support seen there is upstream. A fork plan for adapters read from GGUF metadata is *(not found in the repository)*.

---

## E. Server and CLI features

### reasoning-effort — reasoning effort allow-list, fallback and token floor
- Hook table rows: 3 required.
- Surface: `--reasoning-effort-allow`, `--reasoning-effort-fallback`, `--reasoning-max-tokens-floor`, env `LLAMA_ARG_REASONING_EFFORT_ALLOW`, `..._FALLBACK`, `LLAMA_ARG_REASONING_MAX_TOKENS_FLOOR`.
- Hook sites: `common/arg.cpp`, `common/common.h`, `tools/server/server-common.cpp` / `.h`, `tools/server/server-context.cpp`. Tests: none found. Doc: not documented *(help text only)*.

### cvec — per-sequence control vectors
- Hook table rows: 5 required.
- Surface: `--cvec-dir`, `--cvec-mode`, env `LLAMA_ARG_CVEC_DIR`, `LLAMA_ARG_CVEC_MODE`; API `llama_set_adapter_cvec_seq`.
- Hook sites: `common/common.cpp`, `common/common.h`, `include/llama.h`, `src/llama-adapter.cpp` / `.h` (`llama_adapter_cvec`), `src/llama-context.cpp` / `.h`, `src/llama-graph.cpp` (`build_cvec`).
- Tests: `tests/test-cvec.cpp`. Doc: `docs/development/qwen4-35b-a3b.md`.

### checkpoint-every-nt — periodic checkpoints during prompt processing
- Hook table rows: 2 required.
- Surface: `--checkpoint-every-nt` (short form `-cent`), `LLAMA_ARG_CHECKPOINT_EVERY_NT`.
- Hook sites: `common/arg.cpp`, `common/common.h`, `tools/server/server-context.cpp`. Tests: none found. Doc: not documented.

### kv-head — `--kv-head`
- Hook table rows: 2 required.
- Surface: `--kv-head`, `LLAMA_ARG_KV_HEAD`. Hook sites: `common/arg.cpp`, `common/common.cpp`, `include/llama.h`, `src/llama-context.cpp`, `src/llama-cparams.h`, `src/llama-graph.cpp`, `src/llama-hparams.cpp` / `.h`. Help text and exact semantics were not read for this draft; purpose and tests: *(not determined here)*.

### fork-tools — standalone tools
- Hook table rows: none (see "What the check does not catch").
- `tools/kld-compare`, `tools/logits-dump`, `tools/mtp-export`, `tools/kv-mean-center`, `tools/llama-config-ui`, `tools/server` additions. Built through their `CMakeLists.txt`; no CI step runs them.

### gpu-support-gate — strict mode of `test-backend-ops` (`--required-support`)
- Hook table rows: 3 required.
- Surface: `test-backend-ops --required-support <list>`; the list `docs/development/fork-gpu-support.tsv` (columns backend, op, weight type, activation type, note; `*` matches anything, `-` an absent source).
- Fork-owned files: `docs/development/fork-gpu-support.tsv`, `tests/required-support-selftest.tsv`.
- Hook sites: `tests/test-backend-ops.cpp` (`required_support_load`, `required_support_find`, the check in `test_case::eval` before a declined case is skipped, the option and the per-line summary in `main`) · `tests/CMakeLists.txt` (three ctest cases).
- Behaviour: a case whose backend declines it and whose op and types match a line for that backend fails with "declined, but listed in --required-support"; an unlisted declined case is still skipped. The weight type is `src[0]` (for FLASH_ATTN_EXT the K cache, `src[1]`; for SET_ROWS and CPY the destination), the activation type `src[1]` (`src[0]` for FLASH_ATTN_EXT, SET_ROWS and CPY). At the end each line prints how many cases it matched and how many were declined, and warns when none matched.
- Backends: any; the list's lines are per backend (name prefix).
- Tests: ctest `test-backend-ops-required-support-fails` (a listed case the CPU declines fails the run), `-control` (the same cases without the list pass), `-unlisted` (a declined case the list does not name is skipped). Notices GPU fallback? This is the check that does, run on a GPU machine (the GPU gate above); not in CI.

---

## F. CUDA-only knobs (no separate feature, but env-gated behaviour)

### cuda-l2-hint — L2 persistence hints
- Hook table rows: 3 required.
- Fork-owned file: `ggml/src/ggml-cuda/l2-hint.cuh`. Hook sites: `ggml/src/ggml-cuda/fusion.cu` (`ggml_cuda_l2_hint_for_node`), `ggml-cuda.cu` (`g_ggml_cuda_l2_hint`), `mmvq.cu`. Tests: none. Doc: none.

### cuda-batch-invariant — batch-invariant kernels
- Hook table rows: 3 required.
- Surface: env `GGML_CUDA_BATCH_INVARIANT`. Hook sites: `ggml/src/ggml-cuda/common.cuh` (`ggml_cuda_batch_invariant`), `fattn.cu`, `fattn-common.cuh`, `mmq-few.cu`, `mmvf.cu`, `ggml-cuda.cu` (`ggml_cuda_mul_mat`). Doc: `docs/development/kv-exact-tail.md`.

### cuda-topk-select — top-k selection kernel
- Hook table rows: 1 required.
- Surface: env `GGML_CUDA_TOPK_SELECT`. Fork-owned file: `ggml/src/ggml-cuda/top-k-select.cuh`. Hook site: `ggml/src/ggml-cuda/top-k.cu` (`ggml_cuda_op_top_k`). Doc: none.

### cuda-op-timing — per-op timing report
- Hook table rows: 2 required.
- Surface: env `GGML_CUDA_OP_TIMING`. Hook sites: `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_op_timing`, `ggml_cuda_graph_evaluate_and_capture`, `ggml_cuda_graph_launch_chunk`). Doc: `docs/development/flash-next-runtime-2612.md`, `docs/development/upstream-convergence-2026-12.md`.

### cuda-misc-knobs — other fork env knobs found in CUDA sources
- Hook table rows: none (see "What the check does not catch").
- `GGML_CUDA_ARN_PRE`, `GGML_CUDA_BATCHED_CPY`, `GGML_CUDA_FA_PAD72`, `GGML_CUDA_FA_PREFILL_F16`, `GGML_CUDA_GB10_*`, `GGML_CUDA_MMVQ_TALL_EXT`, `GGML_CUDA_PREFILL_COMPACT`, `GGML_CUDA_PREFILL_OPT`, `GGML_CUDA_Q1_BITSERIAL`, `GGML_CUDA_RMS_NORM_VECTOR`. Locations in `ggml/src/ggml-cuda/*`; none of these has a test or a doc on `main` *(not documented)*.

### cuda-sysmem-warning — shared system memory warning
- Hook table rows: 2 required.
- Hook site: `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_op_offload_min_batch`; messages about shared system memory). Tests: none.

---

## G. CPU

### cpu-quant-kernels — fork CPU kernels for Prism / S1_32 types
- Hook table rows: 5 required.
- Surface: env `PQ2_SGEMM`, `GGML_S1_32_DOT`.
- Hook sites: `ggml/src/ggml-cpu/ggml-cpu.c` (type traits for each fork type) · `ggml/src/ggml-cpu/quants.c` / `quants.h` (`ggml_vec_dot_*_generic`) · `ggml/src/ggml-cpu/arch/x86/quants.c`, `arch/x86/repack.cpp`, `arch/arm/quants.c`, `arch/arm/repack.cpp` · `ggml/src/ggml-cpu/arch-fallback.h` (the fallback aliases for every arch; 67 mentions) · `ggml/src/ggml-cpu/repack.cpp` / `.h` (`repack_pq2_0_to_pq2_0_4_bl`) · `ggml/src/ggml-cpu/llamafile/sgemm.cpp` (`pq2k_sg_dpbusd`).
- Tests: `test-quantize-fns`, `test-backend-ops` (CPU vs CPU only). Doc: `docs/development/ternary-performance-tuning.md`.

---

## H. Other backends (type and op support is source-read; backends were not run)

### vulkan-fork
- Hook table rows: 4 required.
- Present: `GGML_OP_TURBO_WHT` (`turbo_wht.comp`, `pipeline_turbo_wht`), PQ2_0, PQ2_0M, PTQ1_0, PQ1_0, S1_32 `supports_op`.
- **Not wired although the shader files exist**: `dequant_tq4_1s.comp`, `mul_mat_vec_tq4_1s.comp`, `dequant_turbo3_0.comp` (they are not in the shader generator's type list in `vulkan-shaders-gen.cpp`).
- Doc: `docs/development/upstream-prism-convergence.md`.

### metal-fork
- Hook table rows: 2 required.
- Present: `kernel_turbo_wht`, PQ2_0 / PTQ1_0 / PQ1_0 / PQ2_0M kernels and `GGML_METAL_*` knobs (`ggml-metal-device.cpp/.m`, `ggml-metal-ops.cpp`, `kernels/mul_mv.metal`, `mul_mm.metal`, `quantize.metal`).
- Absent: TQ3_1S / TQ4_1S, turbo KV types, GDN raw-gate / rows variants (the last on purpose, per the 2026-12 doc).

### sycl-fork
- Hook table rows: 2 required.
- Present: PQ2_0 and PTQ1_0 XMX/DPAS paths, `w8a8`, `ptq1-t2`, `ternsycl`, fused GDN (`gated_delta_net.cpp`, `ggml_sycl_op_gated_delta_net_fused_cache`), FA decode (`fattn-dec.cpp`), many `GGML_SYCL_*` env knobs (see `ggml/src/ggml-sycl/`). Tests: none run in CI.

---

## I. Loader

### basalt-loader — `.basalt` model file as a second load format (loader only, on `main`)
- Hook table rows: 3 required.
- Fork-owned files: `src/llama-basalt.cpp` / `.h`, `src/basalt/` (MIT-licensed code taken from the Basalt engine, headers carry provenance; list in `src/basalt/PORTED.md`), `licenses/` entries.
- Hook sites: `src/llama-model-loader.cpp` (`llama_basalt_view`, `llama_model_loader::llama_model_loader`, `init_mappings`) · `src/llama-model-loader.h` (`BASALT_IDX_PACK`, `BASALT_IDX_DERIVED`) · `src/llama-moe-cache.cpp` (`basalt::` calls).
- Tests: `tests/test-basalt-view.cpp`. Doc: `docs/development/basalt-port.md`, `src/basalt/PORTED.md`, `NOTICE.md`.

---

## J. Branch-only features (`feat/basalt-port`, 31 commits ahead of `main`; read from that branch)

The branch adds Basalt CUDA kernels behind the existing ggml ops (`MUL_MAT`, `MUL_MAT_ID`, `GET_ROWS`) and fusion entry points
in the CUDA graph loop. They are model-agnostic and engage on the type, not on the model name.

### basalt-dense — row-scaled int8 dense mat-mul
- Hook table rows: none (see "What the check does not catch").
- Fork-owned files: `ggml/src/ggml-cuda/basalt-dense.cu` / `.cuh`; vendored Basalt code under `ggml/src/ggml-cuda/basalt/`.
- Hook sites: `ggml/src/ggml-cuda/ggml-cuda.cu` — `ggml_cuda_mul_mat` (`dst->src[0]->type == GGML_TYPE_I8` → `ggml_cuda_basalt_dense`), `ggml_backend_cuda_device_supports_op` (`case GGML_TYPE_I8` → `ggml_cuda_basalt_dense_supported`); `ggml/src/ggml-cuda/CMakeLists.txt`.
- Env: `LLAMA_BASALT_INT8_AS_Q8_0`, `BASALT_I8_RASTER`, `GGML_CUDA_BASALT_OFF`, `GGML_CUDA_BASALT_ON`, `GGML_CUDA_BASALT_LOG`.
- Tests: `tests/test-basalt-dense.cpp`; `tests/test-backend-ops.cpp` has additions on the branch. Notices GPU fallback? Only on a GPU.
- Doc: `docs/development/basalt-port.md`, `src/basalt/PORTED.md`.

### basalt-wgemm — FP8 E4M3 weight mat-mul (decode and prompt)
- Hook table rows: none (see "What the check does not catch").
- Fork-owned files: `ggml/src/ggml-cuda/basalt-wgemm.cu` / `.cuh`.
- Hook sites: `ggml_cuda_mul_mat` in `ggml-cuda.cu`: `ggml_cuda_basalt_wgemm_supported` / `ggml_cuda_basalt_wgemm`, `ggml_cuda_basalt_fp8_prompt_supported` / `ggml_cuda_basalt_fp8_prompt`, with the per-row scale `ggml_cuda_op_mul_mat_scale` after it.

### basalt-experts — grouped routed-expert FFN kernels
- Hook table rows: none (see "What the check does not catch").
- Fork-owned files: `ggml/src/ggml-cuda/basalt-experts.cu` / `.cuh`, `basalt-plan.cuh`.
- Hook site: `ggml_cuda_graph_evaluate_and_capture` in `ggml-cuda.cu`: at a `GGML_OP_MUL_MAT_ID` node, `ggml_cuda_basalt_try_experts(*cuda_ctx, cgraph, i)` consumes the gate, up, GLU, down chain.

### basalt-factor — binary-factor (S1_32) routed experts of a decode window
- Hook table rows: none (see "What the check does not catch").
- Fork-owned files: `ggml/src/ggml-cuda/basalt-factor.cu` / `.cuh`.
- Hook site: `ggml_cuda_graph_evaluate_and_capture`: at a `GGML_OP_GET_ROWS` node, `ggml_cuda_basalt_try_factor(*cuda_ctx, cgraph, i)` (from the gate-up bank's pre-scale gather to the down bank's post-scale multiply).

### Other branch changes
- `src/llama-basalt.cpp`, `src/llama-moe-cache.cpp` / `.h`, `src/llama-graph.cpp`, `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml-cpu/quants.c` / `.h` (CPU kernels for the Basalt types; 26 lines in `quants.c`), `GGML_CUDA_OP_TIMING` (a value above 1 sets the report interval), `LLAMA_MOE_CACHE_BLOBS` (env, branch only).
- Engagement: `GGML_CUDA_BASALT_LOG`, the "Basalt mechanism log" (printed through `basalt::log`), `GGML_SCHED_DEBUG=2`.
- Tests on the branch: `tests/test-basalt-dense.cpp`, `tests/test-basalt-view.cpp`; none would fail if a Basalt kernel fell back to the generic path, because the generic path is also correct (`GGML_CUDA_BASALT_OFF` selects it) *(inferred)*.
- Doc: `docs/development/basalt-port.md`.

---

## K. Build

### windows-build — MSVC `ASM_MASM` project guard
- Hook table rows: none (the two former `known-loss` rows were removed on 2026-12-13; see "Known losses", "Deliberately not restored").
- Surface: `ggml/CMakeLists.txt` `project("ggml" ...)`; policy `CMP0194`.
- Hook sites: none. `ggml/CMakeLists.txt` has `project("ggml" C CXX ASM)` and no `CMP0194` block, as upstream does. The guard was a fork addition of 2026-06 that the August 2026 merge dropped; a Visual Studio generator configure works without it, so it is not carried. `AGENTS.md` item 12 says so.
- Backends: n/a. Tests: none. Notices GPU fallback? n/a.

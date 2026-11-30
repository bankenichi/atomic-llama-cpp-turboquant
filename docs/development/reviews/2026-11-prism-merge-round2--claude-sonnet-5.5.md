# Review: round 2 of the Prism merge (fixes after the first review) and the packed-line merge

Written by an AI model, Claude Sonnet 5.5 (`claude-sonnet-5-5`), as an independent reviewer. It was not
written by the implementer of these commits, and it is committed unedited.

Covers:

- Branch `integration/prism-2026-11-26`, commits `fb3525726..cc2e9201b` (20 commits, one fix each). They
  answer the first review (`docs/development/reviews/2026-11-prism-merge--claude-sonnet-5.5.md`, findings
  I-1 and M-1 to M-9) plus four further items: the previously failing or unbuildable tests, the sm_61
  FlashAttention fault, the sm_120a misaligned shared read, and the `MUL_MAT` error metric.
- Branch `int/stage3-qwen` (the "packed factor experts" line, types `S1_32` = 245 and `PQ1_0` = 144,
  `GGML_TYPE_COUNT` = 246): merge commit `aac6e5166` (parents `0d7704440` and `ea855d3e5`) and the second
  merge `92c5125b8` (parents `aac6e5166` and `8a7ac1c3b`).

Method: read the diffs and the surrounding code; `git show --remerge-diff` for the merge; a per-file count
of every `S1_32` and `PQ1_0` mention in both parents against the merge result; read-only git; and, on
already built CPU binaries, `test-chat`, `test-prism-hadamard-skip`, `test-kv-mean-center` and
`test-backend-ops test -b CPU -o GET_ROWS -p pq2_0m` (all pass; those binaries were built a few minutes
before the commits that carry the matching fixes, so they show the fixes work but not that the head
commit was rebuilt). No GPU was used, nothing was built, no CI log was read, and Metal, Vulkan and SYCL
were not reviewed.

## Verdict

- Integration branch: **fit for main as is, as far as code review can tell.** Nothing blocks. Seven Minor
  items below are optional. The gates AGENTS.md asks for and that nobody has run (a real MTP, DFlash/DSpark
  or Gemma-assistant draft through the new draft-position rule; the model-level checks the implementer
  lists as not verified) are still the owner's to run before the push; this review cannot replace them.
- Packed line, the merge itself: **sound.** All six hand resolutions are right, and no case or table entry
  was lost for either type.
- Packed line, as a branch: **not ready for main** for reasons that are not the merge's (research code,
  see the implementer's list), and its tip still carries a CI step that cannot pass (Important, below).

## Findings

No Critical findings.

### Important

**I-1. The packed line's workflow ends in a step that fails on every run.**
`.github/workflows/windows-cuda.yml:296-306` on `int/stage3-qwen` (`92c5125b8`) still runs `ctest` against
the CUDA build. The fix `cc2e9201b` (CPU tests from a CPU-only build) is not on that branch
(`git merge-base --is-ancestor cc2e9201b 92c5125b8` is false). The CUDA build's executables import the
NVIDIA driver library, which the runner does not have, so 53 of 67 tests die at start (the implementer saw
this in run 46361328886). Because the step runs after the upload, the artifact still exists, but every
push to `int/**` is red, and a merge of this line to `main` without that commit would turn `main`'s
workflow red too.
Fix: merge `integration/prism-2026-11-26` (head `cc2e9201b`) into `int/stage3-qwen` before anything else.
It is a workflow-only change; one CI run confirms it.

### Minor

**M-1. The `MUL_MAT` metric change is wider than its cause.** `tests/test-backend-ops.cpp:6186-6197`
applies the `k/9` output-power floor to every `test_mul_mat` with fewer than 16 outputs, whatever
`type_a` is, not only to the activation-quantizing types whose CPU reference (Q8_K, one scale per 256) and
GPU path (q8_1, one scale per 32) differ. For an exact type with one output, a draw whose realized power
is small now gets a tolerance up to 100 times looser than before. I checked the implementer's claim and it
holds for what it is meant to catch: the threshold is 5e-4 times `k/9`, a dropped 32-value chunk of a
`k = 1024` dot product has error power 32/9, and the probability that it exceeds the threshold is
P(|z| > 0.126) = 0.90 for one output and 1 - exp(-0.016) = 0.984 for two, the figures the implementer
gives. Cases with 16 or more outputs, and `test_mul_mat_hadamard` (`:6377`), keep the old metric exactly.
Residual weakness: a structural bug confined to a single few-output case escapes one run in ten (n = 1);
the cases with 16 or more outputs in the same loop share the kernels, so this is covered in practice. A
purely multiplicative error of about 3 % is caught in roughly half of the one-output draws instead of all
of them.
Fix (optional): restrict the floor to `type_a` in the quantized set, e.g.
`if (n_out >= 16 || !ggml_is_quantized(type_a)) return test_case::err(a, b, n_out);`.

**M-2. The Python tests are silently absent from CI.** `tests/CMakeLists.txt:351-394` registers
`test-jinja-py`, `test-conversion-fp8` and `test-kv-cache-scales` only when the interpreter imports
`jinja2`, or `numpy`, `torch` and `safetensors`. Otherwise the only trace is a CMake `STATUS` line. On the
runner (CI run 46361961675, as the implementer reports) none of them is registered, so CI never runs
them, and a green `ctest` does not say so. Locally, where the modules exist, they run (25/25 for fp8).
This is not a regression against the earlier state (CI ran no tests before), but it is a skipped case.
Fix: `message(WARNING ...)` instead of `STATUS`, and install `jinja2` (small) in the CPU test step so at
least `test-jinja-py` runs; torch is too heavy for that step.

**M-3. The sm_61 exclusion is correct as a scope, but its cause is unproven.** `fattn-vec.cuh:144-154`:
`use_sparse_v` is `false` only when `__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA` (700) on CUDA; HIP, MUSA and
every arch from sm_70 up compile to `true`, so `if (use_sparse_v && dominated) continue;` (`:385`, `:425`)
is the old code there. `sparse_v` appears nowhere else under `ggml/src/ggml-cuda`, so no other kernel is
affected. The result on sm_61 is not bit-identical to the old code, and not to sm_70+: the V rows with
weights below 1e-6 are now accumulated (slightly more accurate, and slower). The loop body holds no
warp-collective operation, so a divergent `continue` is not undefined behaviour here; the implementer's
experiments (branch form fails, branchless predicate passes, PTX JIT also fails) point at the compiler,
but the faulty transformation was not isolated, so a latent problem in the kernel cannot be excluded. It
was tested on one card, five runs of 5188 cases plus the whole suite; sm_52 and sm_60 get the same
exclusion untested. The comment names a local driver version ("582.78"); say "the driver's PTX JIT" and
leave the number out of public source.

**M-4. The evidence for the sm_120a workaround is not reproducible from the repository.**
`fattn-common.cuh:581-593`. The change itself is sound (see "Checked"). But the proof that the miscompile
is gone is a SASS scan done by a script that lives outside the repository, and a regression would only be
seen on an sm_120a GPU run (the existing `FLASH_ATTN_EXT` pq2_0m case, which does fail without the fix).
Fix (optional): put the scan script under `scripts/` or write its command into the commit/doc, so the next
CUDA upgrade can be checked the same way.

**M-5. `test-ngram-cache-draft` depends on MSVC STL internals.** `tests/test-ngram-cache-draft.cpp:22-33`
uses `std::_Big_allocation_threshold` and `std::_Non_user_size`. They are guarded by `_MSVC_STL_VERSION`
and x86/x64, so only an MSVC STL that renames them breaks the Windows build (a compile error, not a wrong
pass). The assertion itself is not weakened: it still demands that the drafter's input buffer is the one
allocation counted. Acceptable; note it.

**M-6. `common_chat_peg_parse` can now reject a call that contains a legitimate U+FFFD.**
`common/chat.cpp:1948-1971`. The corruption check now runs whenever the result or any AST node recorded
malformed UTF-8. A tool call whose arguments legitimately contain the character U+FFFD, in a message that
has a malformed byte elsewhere (say in the reasoning text), is rejected. The old retry path had the same
property; the fix widens how often it applies, and it is the safe direction for a security check. In
partial (streaming) parsing the same throw can now happen mid-stream where the first parse used to
succeed; how the server handles a throw from the partial parse was not checked.

**M-7. The draft-position rule has no unit test, and the report mislabels M-9.** The rule
(`src/llama-context.cpp`, `llama_*_draft_owns_target_positions`) is verified by build and by existing
tests that do not reach it. A synthetic-model test in the style of `test-prism-hadamard-skip` could pin the
arch list (EAGLE3, DFlash, DSpark, Gemma assistant: false; an MTP context without `ctx_other`: true).
Separately, the implementer's report maps first-review M-9 to `test-ngram-cache-draft`; M-9 was
`test-kv-mean-center`, which is also fixed (`80252b11a`) and passes.

## Checked and found correct

1. **Test changes: nothing weakened.** `test-chat` (`tests/test-chat.cpp`): the body is untouched; `main`
   only gains a `try/catch` that prints the exception and returns 1. `test-kv-mean-center`: only the
   metadata writer changed (a local `kv_writer` through `llama_arch_kv_name`); all assertions are kept; it
   runs and prints OK. `test-batch-alloc`, `test-server-component`: compile fixes only (`static constexpr`;
   an explicit temporary for `write(T&&)`). `test-ngram-cache-draft`: see M-5. `test-jinja`: reads
   `LLAMA_TEST_PYTHON`, otherwise the old names. `test_conversion_fp8.py`: a `gc.collect()` before the
   temporary directory goes. `tests/CMakeLists.txt`: five tests that use only exported functions now also
   build in Windows shared builds; nothing was removed from any configuration (the shrunken guard only
   adds). `MUL_MAT`: see M-1.
2. **`test-chat` is fixed on the right side.** The test expects a throw for malformed UTF-8 inside a tool
   call argument (`tests/test-chat.cpp:2463-2475`). Since the token-aware `until` parser records malformed
   bytes in `invalid_utf8` instead of failing, the first parse succeeds, the retry never runs, and the
   corruption check that sat only after the retry was bypassed, so the parser (the fork's security check)
   was wrong, not the test. The new condition looks at the result and at every AST node, and builds the
   same message text. The binary passes ("All tests passed!").
3. **CPU `GET_ROWS` for `PQ2_0M`.** It is a real kernel, not a `supports_op` claim: `PQ2_0M` joins the
   generic quantized gather (`ggml-cpu/ops.cpp:5594-5600`), which uses the type's `to_float`
   (`dequantize_row_pq2_0m`, present in `ggml.c` traits). It is consistent with how the cache uses the
   type: writes are `SET_ROWS` (CUDA allows `PQ2_0M` destinations only from F32), reads are the attention
   kernels, and the CUDA `GET_ROWS` list has no `PQ2_0M` (nor the turbo types), so CPU is the fallback of
   last resort, as for the turbo types already in the same list. `test-backend-ops -b CPU -o GET_ROWS
   -p pq2_0m`: 8/8.
4. **sm_61 exclusion limited to below sm_70 and a pure skip of an optimisation:** see M-3 for the exact
   preprocessor condition and what stays different.
5. **`quantize_q8_1_to_shared`.** All lanes of an 8-lane group (`QI8_1`) hold bit-identical `d` and `sum`
   after the xor butterfly with masks 4, 2, 1: `fmaxf` and IEEE addition are commutative, and at each step
   a lane and its partner add the same two operands, so the eight stores write equal bits to one address.
   Writing the same value from several lanes of one warp is benign. Different warps (`threadIdx.y`) stage
   different columns `j`, so they never share an address. For `ni < 32` only lanes below `ni` store, as
   before. A group that straddles `ni` still has all lanes computing the same reduced values, since
   shuffles run in every lane. The helper has one caller (`fattn-vec.cuh:205`, `Tds = float2`; the `half2`
   branch is unused). The stored values are unchanged for every type; only the lane condition went. The
   cost is a few extra shared stores.
6. **I-1 guard.** `src/llama-model.cpp:1743-1746` sits after `load_arch_hparams`, where
   `dsv4_hc_mult` and `n_lora_kv` are set (`dflash.cpp:111-115`, same predicate that selects the DSV4 and
   Mistral Large 4 backbones), and after `load_hparams_hadamard` (`:1548`) has filled the maps. It refuses
   only when the file carries prism.hadamard weights, so a DFlash draft without them is unaffected. The
   graphs left in the allow-list read every foldable weight through `build_lora_mm`: `dflash.cpp` lines
   342, 506-508, 651-659, 705, 747, 881 and the shared `build_ffn`/`build_attn`; the only plain
   `ggml_mul_mat` calls are on activations (`dflash.cpp:362`, `dflash2.cpp:181`). The three new cases run
   and pass (base, DFlash2 with its selector and conv tensors written as a real file, ML4 refused with the
   new message).
7. **M-1/M-2 of the first review.** One rule, two forms (model before the context exists, context after),
   used by the draft sizing, the window trim and the depth-max check. They agree: a context gets
   `ctx_other` only for a Gemma assistant, EAGLE3 and DFlash/DSpark (`llama-context.cpp:236-254`), all of
   which the rule excludes by arch as well; `ctx_type` is `MTP` only when the types list holds
   `draft-mtp`, which is what the old server check tested. The depth-max assert is now a once-only warning
   plus `spec_process = false`; `.back()` is reached only after `spec_process` and `n_depth_max > 0`, and
   skipping a view that ends past the sized context only skips drafting that deep, as the existing
   start-past-cutoff skip does. No draft kind was found that is mishandled.
8. **Packed-line merge, the six hand resolutions** (`git show --remerge-diff aac6e5166`): `getrows.cu`
   (both `get_rows_cuda_q` calls keep their argument line and `break`), `mmvq.cu` (both
   `mul_mat_vec_q_switch_ncols_dst` calls complete), `ggml-cpu/quants.c` (both quantizer wrappers closed),
   `dequantize.cuh` (the `S1_32` function closed, the `PQ1_0` function opened and closed once),
   `vecdotq.cuh` (same), `ggml.c` (both traits entries closed; the quantize switch has both cases). The
   other 14 conflict files are unions in the right lists. Consistency check by count: for every tracked
   file outside `docs`, the number of `S1_32`/`s1_32` mentions in the merge equals that of the packed
   parent and the number of `PQ1_0`/`pq1_0` mentions equals that of the integration parent (no
   differences in either list), so no case or table row was dropped; the seven CPU op lists in
   `ops.cpp`, the six CUDA converters, MMQ, MMVQ, getrows, `supports_op`, the Ampere MMQ table and
   `generate_cu_files.py` all show both types in place.
9. **Type IDs.** `PQ2_0` 142, `PTQ1_0` 143, `PQ1_0` 144, `PQ2_0M` 145, 240-244, `S1_32` 245,
   `GGML_TYPE_COUNT` 246 in `ggml.h`; gguf-py `S1_32 = 245`, `PQ1_0 = 144`, sizes `(32, 4)` and `(64, 10)`
   equal the block structs; file types `PQ1_0` 144 and `S1_32_EXPS` 245 in `llama.h` and gguf-py; no value
   used twice. The `S1_32` MMQ path is gated by `turing_mma_available(cc)`
   (`mmq.cu`, `ggml_cuda_should_use_mmq`), so sm_61 never reaches the missing Pascal tile config. The fixes
   of this review's first range (I-1 guard, draft rule, `use_sparse_v`, the q8_1 staging) are all present in
   the packed tip.
10. **Workflow.** `cuda_archs` is checked before it reaches `cmd` (`windows-cuda.yml:106`; with `-cnotmatch`
    the match is case-sensitive; `$` also accepts one trailing newline, harmless). The BoringSSL pin is
    tied to the vendored default (`vendor/cpp-httplib/CMakeLists.txt:46` has `0.20261105.0`, the exact
    string the step looks for). Ninja comes from Visual Studio by explicit path with a clear failure
    message. Permissions stay `contents: read`; the new `int/**` trigger keeps the path filter; the
    timeout (330 min) covers the extra 12-minute CPU build; the step runs after the upload so the artifact
    survives a failing test. Documentation (`AGENTS.md`, `docs/build.md`, the ledger row) now matches the
    workflow, including the statement that the artifact has code for sm_61 and sm_120a only.
11. **Public content, first range.** No drive letters, user or machine names, IP addresses or e-mail
    addresses in the 20 commit messages or in any added line, except: the installation folder of Visual
    Studio on the CI runner (workflow, legitimate), GPU model names and test numbers (also in earlier
    published text), and one local driver version in a code comment (M-3). Author and committer are the
    repository's existing no-reply identity; the AI co-author line is present.
12. **Public content, packed line.** The two merge commits add no line that names the private project and no
    path; their messages are clean. The private project's name is in 36 source and test files outside
    `docs`, in 10 commit messages and in documentation of the packed line itself; all of that was in
    `origin/int/stage3-qwen` before these merges, so it did not come in with these commits. Separately, on
    `main` already (not touched by either range): the branch note for the private project's task 29
    (`docs/development/` , the file whose name starts with the project's name) names a path on the owner's
    data drive and the project, and `docs/development/upstream-convergence-2026-11.md`
    (lines near 205, 246 and 249) names data-drive paths, a Python environment folder and a lock-log path.
    The implementer reports the first file only; the second also needs the owner's decision.

## Not checked

- Any GPU run: the reported RTX-class and Pascal results (23648/23648 and 23594/23594 whole suites, five
  times 5188 for `FLASH_ATTN_EXT`, the compute-sanitizer run) were not reproduced; I read the numbers
  only in the implementer's report and the committed GPU-check note.
- CI logs and run IDs (needs the network); the claim that the compiler-cache action's post step runs on a
  cancelled job (first review M-6a); whether the BoringSSL commit named in the workflow is the commit that
  tag points to.
- The Monte Carlo script behind the 14 % / 4.7 % false-failure rates; I checked only the 90 % / 98 %
  detection figures analytically.
- The SASS scan of the fattn-vec instances: only sm_61 and sm_120a were built and scanned. The fix removes
  the lane condition for every architecture, but sm_70 to sm_90 codegen from nvcc 12.8 was not looked at,
  and other kernels with the same "store under `tid % N == 0`, unconditional read" shape were not searched.
- Real draft models through the draft-position rule; a DFlash DSV4 or ML4 draft that borrows a folded
  output head from a target with prism.hadamard (the guard concerns the draft's own weights only).
- `S1_32` kernels at any compute capability other than 12.0 (Turing, Ampere, Ada, Hopper use the Ampere
  tile table; nothing but cc 12.0 has run) and the `GGML_CUDA_S1_32_*` switches.
- Windows shared-library builds and the Python tests (not run here); Metal, Vulkan, SYCL, HIP, MUSA.

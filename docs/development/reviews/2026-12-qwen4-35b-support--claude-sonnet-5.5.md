Written by Claude Sonnet 5.5 as an independent, read-only review of commits 3770d4f7a..652e4eb5e (branch feat/qwen4-35b-support), 2026-12-09.
# Review: Qwen4-35B-A3B support (2 commits)

## Verdict

**Approve with fixes.** I found no must-fix defect. The projection math, the stream layout, the mask row order, graph reuse and the prompt-cache tagging are correct as far as reading shows. There is one silent-wrong-output hole (slot save/restore, finding 1) and a test-fixture gap (finding 2) that I would close before relying on this for the real 40-layer model.

What I did:
- Read the whole range (`git diff`) and the surrounding code it plugs into: `llm_graph_result`/`process_ubatch` graph reuse, `sched_reserve`, `llm_graph_input_out_ids`, `qwen4exp` graph, `server_slot` launch / save / restore / copy paths, the prompt cache.
- Compared the converter's metadata with `conversion/qwen.py` `DFlashModel` and `conversion/base.py` `set_gguf_parameters`.
- Read the tests and CMake registrations, and grepped the diff and the commit messages for local paths, drive letters, user, machine and private names, e-mail addresses and job ids.
- Merge `7d3753065` is clean: `git diff 652e4eb5e 7d3753065` equals `git diff 3770d4f7a a9855d5b2` (3 files, launcher README/profile/script only).
- CI run 48446329835 (Windows CUDA build, workflow_dispatch on `7d3753065`): `in_progress`, about 5 minutes old when I read it. I did not wait for it.

What I did not do: build, run any test, run on CUDA, load a real model or a real Strata pack, or read the Strata sources (offline, read-only). Claims in the docs about the real model, the real pack round trip and the acceptance rates (32.5 % vs 23.4 %) are therefore unverified by me.

Privacy: no local path, drive letter, user or machine name, private project name, job id or non-noreply e-mail in the diff or in either commit message. The only drive-letter text is `C:\...` as an example in a code comment (`common/arg.cpp`). The author e-mail is the GitHub noreply address.

What checked out:
- Projection: `u = d/sqrt(|d|)`, `h - (h.u)u = h - |d|(h.v)v`. Shapes are right: `ggml_mul_mat(dir[n_embd,1], x[n_embd,S,T])` gives `[1,S,T]`, which broadcasts against `u` repeated to `[n_embd,S,T]` and against the `[1,1,T]` mask. This matches the qwen4exp layout `[n_embd, hc, n_tokens]`.
- A masked-off token gives `x - u*0 = x` and `x + d*0`, so bit-identical to no vector except the sign of a zero.
- The mask rows for a cropped last layer are built in `ubatch->output` order, the same order as `llm_graph_input_out_ids`.
- Flipping the per-sequence switch on calls `sched_need_reserve`, which clears `gf_res_prev_active`, so a pre-flip graph cannot be reused. `llm_graph_input_cvec::can_reuse` is consistent with the out-ids input.
- Add mode without the switch goes through `cvec->apply_to(ctx0, cur, il)`, the stock op.
- The block-input tap is read before the layer crop, so it has `n_tokens` rows, `ne[0] == n_embd`, as the `layer_inp_dev` path (`llama-graph.cpp` set_rows) and the host extraction path require. The tensor is marked output on the host path, and is a source of a graph node on the device path.

## Findings

### 1. [should-fix] Slot save/restore does not carry the control-vector tag (`tools/server/server-context.cpp:3696`, `:3706`)

`SERVER_TASK_TYPE_SLOT_RESTORE` does `slot->prompt.clear(); slot->prompt.tokens = std::move(restored);` and loads checkpoints and the draft state. It never sets `slot->prompt.cvec`, and the slot file does not store the setting (the same TODO the code already has for `lora`, `server-slot-sched.h:29`). The seq switch of the slot is also not touched.

Failure scenario (needs `--slot-save-path`, which is opt-in):
1. A request with `"control_vector": false` fills slot 0 and the slot is saved.
2. Later, after a default (steered) request, the file is restored into slot 0. `slot.prompt.cvec` is still `true`, so the restored unsteered KV and checkpoints look like steered state.
3. The next default request that shares a prefix reuses unsteered KV and decodes with a mixed state, silently, with no log line. The reverse direction fails the same way.

The new tagging is therefore not complete for "anything else in the server that reuses KV across requests".

Fix, cheapest first:
- (a) When a control vector is loaded, write the setting into the slot file (next to the tokens) and restore it into `slot->prompt.cvec`; refuse or clear for files without the tag.
- (b) Or mark restored state as "unknown" (for example set `prompt.cvec` to the opposite of the next task, or add a tri-state) so the first launch clears it.
- (c) Or document that slot files must not be mixed across settings and clear the restored prompt when `has_cvec()`.

### 2. [should-fix] The fixture has two layers, so the one steered layer is the last (cropped) layer; the real model's mix of both mask inputs is untested (`tests/test-cvec.cpp:270-348`, `tests/CMakeLists.txt:312-322`)

You flagged this one, and it is a real gap, and larger than "only one layer is steered". With `n_layer = 2` and range `1..n_layer-1`, the only steered layer is layer 1, which is `il == n_layer - 1`. Consequently:
- The `n_tokens`-sized `mask` and the `n_outputs`-sized `mask_out` are never both read in one graph. On the real model, layers 1..38 read `mask` and layer 39 reads `mask_out`, in one graph, in every prompt-processing ubatch that only wants the last logit. In the test, "all outputs" runs build `mask` only (`n_outputs == n_tokens`) and "last output" runs build `mask_out` only.
- Reuse of the same `mask` tensor by many layers (lazily created once in `build_inp_cvec_mask`) is not exercised.
- Row indexing `il - 1` in `apply()` for `il > 1` is not exercised: the test's `dirs` row for layer 1 is row 0, so an off-by-one in the layer-to-row map for higher layers is invisible. (The block at `:348`, `if (n_layer >= 4)`, which would cover it, never runs.)
- A non-last layer's cvec op on an uncropped tensor next to a cropped last layer (the actual graph shape) is never compared against the double reference.

Failure scenario: a regression that breaks sharing of the mask across layers, or that mis-sizes `mask_out` when both exist (for example a change in `build_inp_cvec_mask`'s branch order), passes `test-cvec` and fails only on the real model with `ubatch < n_prompt`.

Fix: add a 4-layer (or more) variant of the llama and qwen4exp fixtures (the generator has a layer-count option or can take one) and let the `n_layer >= 4` branch run; also compare (d) and (e) on that fixture. Cheap and it covers all four points.

### 3. [should-fix] `gguf_dflash2_pack.py` silently drops metadata that `DFlashModel` writes (`gguf-py/gguf/scripts/gguf_dflash2_pack.py:270`, `:340`, `:356`)

Compared with `conversion/qwen.py` `DFlashModel.set_gguf_parameters` plus `conversion/base.py` `set_gguf_parameters`, the converter does not write or refuse:
- RoPE scaling (`rope_type` linear/yarn/longrope and the yarn factors, `base.py:2040-2066`). The converter reads `rope_parameters` only for `rope_theta` and `partial_rotary_factor`. A drafter config with yarn scaling converts without complaint into a model that ropes differently. `rope_theta` is the only RoPE value the pack records and checks.
- `input_embedding_scale` (`add_embedding_scale`).
- `use_bidirectional_attention` (base writes `causal = False` for it; the converter only reads `is_causal` / `dflash_config.causal`).
- `context_length`: the converter invents `262144` when `max_position_embeddings` is absent; the HF path writes nothing.

All of this is fine for the current RadixArk config, which is the stated target, but the docstring promises "matches what convert_hf_to_gguf.py writes for the same checkpoint".

Fix: raise `ValueError` when `rope_type` is anything but default, `input_embedding_scale` is present, or `use_bidirectional_attention` is true (so the first unsupported checkpoint fails loudly); or implement them. Drop the invented context-length default or log it.

### 4. [minor] Tap auto-detection depends on a free-text cfg value (`gguf_dflash2_pack.py:289`)

`tap_block = source.startswith("RadixArk/Qwen4")`. If the pack has no `cfg source` line, or Strata mangles the name (the docstring notes spaces become underscores), the tap silently becomes "output". The docs measure 32.5 % vs 23.4 % accepted tokens between the two taps, so a wrong guess is a quiet quality loss, not an error. Fix: when `source` is empty or `--tap auto` cannot decide, error out and require `--tap`; log the decision at INFO (it already does after writing).

### 5. [minor] The pack round-trip test does not check the real Strata format (`tests/test_dflash2_pack.py:107-125`)

The synthetic pack is written by the tool's own `write_pack`, so "GGUF -> pack gives the original byte for byte" only proves the tool is self-consistent (including the 256-byte alignment and the 4096 index padding it assumes). The docs say the release's pack round-trips byte for byte; that is a manual claim, not something the repo can re-check. Fix: commit the index text (not the data) of a real pack as a fixture and assert that `Pack` parses it and `write_pack` regenerates the same header bytes.

### 6. [minor] The server always runs the masked graphs when a vector is loaded (`tools/server/server-context.cpp:1899-1902`)

`llama_set_adapter_cvec_seq(ctx_tgt, slot.id, true)` at slot init turns on the per-token mask for every server with a vector, so the "add mode is the stock path" guarantee holds in the library only. In the server every layer pays the extra mask ops: add mode gets repeat+mul+add on `[n_embd, hc, n_tokens]`; project mode gets a mat-vec, two broadcast multiplies and a sub. I expect this to be small next to the MoE layers, but there is no measurement on CUDA and none for decode speed. The alternative (enable lazily on the first `control_vector:false` request) costs a reserve in the middle of serving, so I am not asking for it, only for a one-line measurement in the docs.

### 7. [minor] Tests run on the CPU backend only (`tests/test-cvec.cpp:222-225`)

`mp.devices = { cpu }`. The CUDA path (`ggml_mul_mat` with M = 1 on an F32 non-weight tensor, `ggml_repeat_4d`, the broadcast `mul`, `-sm tensor` splits for hc) is not covered. The bit-identity checks (a), (b), (d) are exactly the kind of check that can differ on a GPU (different kernels for the masked and unmasked graph), and the doc's real-model check was CPU. Whatever the CI Windows CUDA run builds, `test-cvec` will not run on the GPU from the registration alone. Suggest running it once with a CUDA device and a relative tolerance, and recording the result.

### 8. [minor] `common/expert-profile.h:6` points at a file that does not exist

"Format and the files seen so far: docs/development/expert-profile.md." There is no such file in the tree (`docs/development` has `qwen4-35b-a3b.md`, which holds the table). Fix: point at `docs/development/qwen4-35b-a3b.md`.

### 9. [minor] Expert-profile loader allocates from untrusted header sizes (`common/expert-profile.cpp:66`, `:84`)

The only bound is `n_layer, n_expert <= 65536`, so a 24-byte header can ask for `rank.assign(2^32)` ints (16 GiB) and a second table of the same size before any size check; `std::bad_alloc` is not caught and escapes a function that otherwise returns false with `err`. Fix: get the file size first and require `20 + 4*n_ranked (+ 4*n_pairs)` bytes before allocating. It is reader-only and unused today, which is why this is minor. Also note it reads host-endian values, so it assumes a little-endian host (fine on the targets, worth a comment).

### 10. [minor] `--control-vector-scaled` error message and parsing (`common/arg.cpp:3090-3097`)

- A Windows path with no scale (`C:\v.gguf`) is now split at the drive colon and fails with the bare `stof` exception text, no longer the "FNAME:SCALE" message. Wrap `std::stof` and rethrow the format message, and use the `pos` out-parameter to reject trailing garbage (`1.0abc` is accepted today).
- The split-at-last-colon rule is correct for `C:\a\b.gguf:1.0` and for POSIX paths; `pos == 0` is rejected, good.
- `--cvec-mode` has `set_env` but `--cvec-dir` does not; make them consistent. `--cvec-mode`/`--cvec-dir` without a loaded vector are silently ignored.

### 11. [minor] Docs inaccuracies (`docs/development/qwen4-35b-a3b.md:37`, `:66`)

- The table row at line 37 puts `|d|` inside a table cell. In GFM the pipes split the cell even inside a code span, so the row renders broken. Escape them (`\|d\|`) or move the formulas out of the table.
- Line 66 says a mixed batch gives "their single-sequence logits (within 1e-8)". The test (`tests/test-cvec.cpp`, check (e)) asserts only that each stays within 1 % of the distance between the two settings; 1e-8 is a measured value, not an asserted one. Say so or tighten the assertion.
- "The release's pack round-trips byte for byte (sha256 equal)" is not reproducible from the repo (see finding 5).

### 12. [note] Block-input tap is a context-wide flag (`common/speculative.cpp:2459-2473`, `src/llama-context.cpp` `set_embeddings_layer_inp_block`)

`llama_set_embeddings_layer_inp_block(ctx_tgt, true)` is one switch on the target context and is never reset when the speculative object goes away. Two drafters on one target that want different taps (a block-input DFlash2 next to a stream-mean DFlash/EAGLE3) would both get the block input; the later `set` wins silently. Also a tap id equal to `n_layer` (the final hidden state) has no tensor in either mode and aborts on the `layer input tensor is null` assert at graph build, so a pack whose `taps + 1` reaches `n_layer` fails hard; check at load. I could not confirm how the M-RoPE rollover re-injects stored features at runtime; by reading, the stored rows have the same width and layout in both modes, so it should work unchanged, but there is no test that captures with the block tap and re-injects.

### 13. [note] Multi-sequence tokens follow the first sequence (`src/llama-graph.cpp` `llm_graph_input_cvec::set_input`, `include/llama.h:861`)

Documented in `llama.h`. The server does not create shared-seq tokens (only `common_batch::add_seq` users such as `common/speculative.cpp:5872`), and `n_cmpl` children copy KV after the parent's prompt, with the same params. If a future caller ever shares one token between slots of different settings, the second slot gets the first's setting without a diagnostic. Cheap guard: assert (or log once) when `n_seq_id[i] > 1` and the sequences disagree.

### 14. [note] `set_seq` is not thread-safe (`src/llama-adapter.cpp` `set_seq`/`seq_enabled`)

`seq_off` is resized in `set_seq` and read in `set_input` with no lock. The server calls both from its one processing thread, so it is fine there; library callers that call `llama_set_adapter_cvec_seq` from another thread while a decode runs can race. A one-line note in the `llama.h` comment is enough.

### 15. [note] Attribution to Strata (`NOTICE.md`, `docs/development/qwen4-35b-a3b.md`, converter docstring)

The NOTICE entry is specific (which Strata files describe which feature) and states that no code is copied; the table row is accurate to what is in the diff. I found no copied code, but I could not read the Strata sources, so I cannot rule out derived tables. The converter's `TOP_NAMES`/`LAYER_NAMES` mapping and `write_pack` ("exactly as Strata's dflash2_pack.py lays it out") are format facts re-derived from its writer; that is normally fine, but if any of that text was transcribed rather than re-derived, the MIT notice (copyright line and permission text) should sit in the file header, not only in `NOTICE.md`. The copyright line "Niko1221 and the Strata contributors" and the llama.cpp PR number #33786 were not checked by me. Upstream credit is present.

### 16. [note] Things I checked and found fine (no action)

- `nonzero[]` is rebuilt on every `apply()`, and `apply()` always sets `sched_need_reserve`; a stale project-mode row is not read in add mode.
- `build_inp_cvec_mask`'s hard `GGML_ASSERT` on an unexpected row count only triggers when the per-sequence switch is on and a model's `cur` is neither `n_tokens` nor `n_outputs` rows; the server enables the switch for every model with a vector, so a model with another row count would abort at graph build instead of falling back. All qwen4exp/llama paths in the tests pass; other architectures were not run.
- Host prompt cache: `alloc` (duplicate and obsolete-entry checks), `find_better`, `has_better`, `load` and `select` all compare the tag; `server_prompt::clone` copies it; `copy_prompt_to`/`copy_state_to` copy it and `launch_slot_with_task` then clears on mismatch. A state with the other setting counts as empty in `find_better`, so any cached state of the new setting wins, and the outgoing state is saved with its own tag. `test-server-spec-state` covers `alloc`/`has_better`/`load`; `select` and `launch_slot_with_task` have no unit test.
- Context checkpoints live in `slot.prompt.checkpoints`, cleared by `prompt.clear()` and saved/restored with the tagged state. Speculative/draft state follows the same tag via the cache entry; verification batches and drafts use `slot.id` as the sequence, so they follow the slot's setting. The draft context has no vector and no mask, and its memory is reset by the existing `seq_rm(slot.id, 0, -1)` at position zero.

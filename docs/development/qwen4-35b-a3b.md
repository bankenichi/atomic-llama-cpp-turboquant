# Qwen4-35B-A3B GSQ-RCO (uncensored) support, 2026-12

What the fork needed to run the `alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF` release the way its model card
intends: the control vector in projection mode (the uncensoring: the weights are untouched), the DFlash2 drafter that
ships as a Strata pack, the vision projector, and the expert profile. The architecture (`qwen4exp`: gated delta-net,
hyper-connections, QSA indexer, n-gram per-layer embeddings) was already supported. Written by an AI agent
(Claude Opus 5.5).

## Running it

```
llama-server -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf   # split 2 = the n-gram table, see the model card
    --mmproj mmproj-F16.gguf
    --control-vector-scaled qwen4-35b-a3b-cvec-nht.gguf:1.0 --cvec-mode project --control-vector-layer-range 1 39
    -md Qwen4-35B-A3B-DFlash2-Q4_0-sel4.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-auto
    ...
```

The drafter GGUF comes from the release's `dflash2-q4_0-sel4.pack`:

```
gguf-dflash2-pack dflash2-q4_0-sel4.pack config.json Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    Qwen4-35B-A3B-DFlash2-Q4_0-sel4.gguf
```

`config.json` is the drafter checkpoint's (`RadixArk/Qwen4-35B-A3B-Dflash2`, a few KB); the target's first split
gives the tokenizer.

## Control vector: projection mode and the per-request switch

The vector file holds one unit direction per layer (1-39, the model card's "N/H/T" refusal directions, cycled). In
llama.cpp's stock add mode it would be *added*; the card projects it out:

- `add` (default, stock): after each layer in the range, every residual row `h <- h + d`
- `project`: `h <- h - ‖d‖ (h · v) v` with `v = d / ‖d‖` (a unit `d` is removed from `h`)

`d` is the sum of the scaled files' `direction.<layer>` rows, as the stock loader builds it. `--cvec-dir single:L`
uses layer L's direction on every layer of the range (project mode). On `qwen4exp` the vector acts after the layer's
second hyper-connection combine (upstream's hook), on each of the four streams of every token.

Implementation (`llama_adapter_cvec`, `llm_graph_context::build_cvec`): project mode stores `u = d / sqrt(|d|)` per
layer, so that `(h . u) u = |d| (h . v) v`, and builds `h - (h . u) u` from a matrix-vector product, a repeat and a
subtraction; zero rows are skipped. Add mode without the switch is the stock code path, unchanged.

Per request: `llama_set_adapter_cvec_seq(ctx, seq_id, enabled)` switches the vector per sequence. Its first call makes
the graphs carry a per-token mask input (1 = steered), so the vector stays in the graph and sequences with and without
it can share a batch; the last layer of a model that crops its rows to the outputs reads the output rows of the mask.
The server makes that call for every slot when a vector is loaded, and a request's `"control_vector": false` (alias
`"experimental_speed_projection": false`, the card's name) runs it on the stock model. Cached state is tagged with the
setting it was computed with, like a LoRA config: a slot's cached prompt of the other setting is cleared at launch, the
host prompt cache and the slot selection skip states of the other setting. Slot files (`--slot-save-path`) do not
record the setting, so a slot whose prompt ran with the vector off is not saved (an error says why), and a restored
slot counts as steered. With a vector loaded the server always runs the masked graph (a mat-vec, two broadcast
multiplies and a subtraction per steered layer, or a repeat, a multiply and an add in add mode); its cost on the GPU is
one of the round's measurements.

`--control-vector-scaled` now takes the scale after the *last* colon, so a Windows path with a drive letter works.

Tests (`test-cvec`, on fixed-seed llama and qwen4exp models of `test-llama-archs` with four layers, CPU backend; with
the last token as the only output, layers 1-2 read the per-token mask and the cropped last layer its output rows in
the same graph):

- add mode through the mask equals the stock add mode bit for bit;
- a sequence switched off equals a context without a vector bit for bit (add and project);
- after each steered layer every residual row is `pre - |d| (pre . v) v` against a double reference (worst relative
  error 8.4e-9 on llama, 1.1e-8 on the four qwen4exp streams, three steered layers each);
- project mode with the mask equals it without the mask bit for bit, with every token as an output and with the last
  token only (the cropped last layer);
- two sequences in one batch, one on and one off, each follow their own setting (asserted: within 1 % of the distance
  between the two settings' logits).

`test-server-spec-state` checks that the prompt cache never hands a state of one setting to a request of the other.

On the real model (CPU, reasoning off): a request with the switch off gave, byte for byte, the answer of a server
started without the vector, and the next default request the steered answer again.

## DFlash2: the Strata pack, and the block-input tap

Strata (MIT) ships the drafter as a DF2P pack (its `terminal/tools/dflash2_pack.py`): ggml Q4_0 / Q8_0 rows in plain
order, f32 norms and conv kernels, bf16 or Q4_0 selector codebooks, behind a text index. `gguf-dflash2-pack`
(`gguf-py/gguf/scripts/gguf_dflash2_pack.py`) writes the GGUF that `convert_hf_to_gguf.py` writes for the same
checkpoint, copying every tensor's bytes: nothing is dequantized or requantized. Every value the pack records is checked
against the drafter's `config.json`, which supplies what the pack does not (causal attention, the sliding-window
layers, the context length, the rotary width); what the HF converter would also write but no pack needs so far (RoPE
scaling, an input embedding scale, bidirectional attention) is refused, not dropped. The tokenizer comes from the
target. `--to-pack` writes the pack back: the release's pack round-tripped byte for byte (sha256 equal; checked by
hand, the pack is not in the repository), and `test-dflash2-pack` checks the round trip, the names, shapes, metadata
and refusals on a synthetic pack written in Strata's layout.

The RadixArk drafter, like SGLang's DFlash taps, reads each target layer's *block input*: the next layer's attention
input after its hyper-connection mix and per-stream norm, not the mean of the streams leaving the layer (Strata's
`--draft-tap block-input`, `core/tap_plan.hpp`). The GGUF says so in `dflash.tap_block_input` (the converter sets it for
a RadixArk Qwen4 pack, `--tap` overrides), the speculative setup then calls
`llama_set_embeddings_layer_inp_block(ctx_tgt, true)`, and `qwen4exp` captures the mixed attention input of the tapped
layer. On the CPU, the same pack converted both ways, four prompts of 128 tokens with seven-token drafts: block input
32.5 % of the drafted tokens accepted, the stream mean 23.4 %.

## Vision

The release's `mmproj-F16.gguf` is a `qwen3vl_merger` projector without deepstack layers, 2,048 wide like the model.
Nothing was missing: the image rows go in as embeddings, M-RoPE sections `[11, 11, 10, 0]` place them, and the n-gram
table hashes the image token (`ple.image_token_id` 248056) for their rows. CPU check: a 160 x 128 image of a red disc
and a blue square (20 image tokens), answer "A red circle sits to the left of a blue square."

## Expert profile

`expert-profile-40x256.bin` is a Strata `STRP` profile (`terminal/tools/make_profile.py`): a ranking of (layer,
expert) pairs for pre-filling an expert cache.

| Bytes | Field |
|---|---|
| 4 | `"STRP"` |
| 4 x u32 | version (1), n_layer, n_expert, slots (the cache size it was made for, in experts) |
| u32 | n_ranked (<= slots) |
| n_ranked x (u16 layer, u16 expert) | the ranking, most used first |
| n_layer x n_expert x i32 | each pair's rank in that list, -1 if not ranked (Strata's own reader stops before it) |

`common/expert-profile.h` reads and validates one (`test-expert-profile`) and reports a ranking in plain layer order.
**The released file is exactly that**: 10,240 slots, layer 0's experts 0-255, then layer 1's, and so on; the table
is the slot index. It was made for a card that holds every expert, so it carries no routing statistics and should not
pre-fill a cache that holds fewer. Nothing in llama.cpp uses the reader yet; a profile with real statistics comes from
Strata's `make_profile.py` over routing traces or its `--expert-profile-save`.

## Provenance

The projection mode, the DF2P layout, the block-input tap and the STRP format follow Strata's sources (MIT,
`Niko1221/Strata` and the `alesha-pro/Strata` fork); no Strata code was copied. Strata names the llama.cpp patches its
projection mode derives from (`01-qwen4exp-cvec-hooks.patch`, `02-cvec-projection-mode.patch` of an
`experimental-speed-projection` package); they were not found in public. The `qwen4exp` hook is upstream llama.cpp
(#33786). See `NOTICE.md`.

## Review

An independent review (Claude Sonnet 5.5, read-only,
[`reviews/2026-12-qwen4-35b-support--claude-sonnet-5.5.md`](reviews/2026-12-qwen4-35b-support--claude-sonnet-5.5.md),
committed unedited) of `3770d4f7a..652e4eb5e` approved with fixes: three should-fix items, no must-fix. Outcomes:

| Item | Outcome |
|---|---|
| 1 slot files do not carry the control vector setting | Fixed: with a vector loaded, a slot whose prompt ran with it off is not saved (an error says why); a restored slot counts as steered |
| 2 the two-layer fixture steered only the cropped last layer | Fixed: `test-llama-archs --n-layer`, a 4-layer fixture for `test-cvec` (three steered layers; the mask and its output rows in one graph; the shorter range runs) |
| 3 the converter dropped what the HF converter would write | Fixed: RoPE scaling, an input embedding scale and bidirectional attention are refused; no invented context length |
| 4 `--tap auto` on a free-text source | A pack without a source needs `--tap`; the decision is logged |
| 5 the round trip is tested on the tool's own writer | Noted above: the release's pack was checked by hand (not in the repository) |
| 6 the server always runs the masked graph | Documented; its cost on the GPU is measured in the round's GPU jobs |
| 7 CPU-only tests | The GPU behaviour is the round's GPU jobs; noted |
| 8, 9 expert profile: a wrong doc pointer; allocation before a size check | Fixed: the pointer; the file size and a bound on the pair count are checked before anything is allocated (tests added) |
| 10 `--control-vector-scaled` messages, `--cvec-dir` env | Fixed: the scale must parse entirely, with the format message; `LLAMA_ARG_CVEC_DIR` |
| 11 docs: a table with `\|d\|`, the mixed-batch bound, the round-trip claim | Fixed |
| 12 the block-input tap is context-wide | Noted: one drafter per target context in the server; a second drafter wanting the stream mean would get the block input |
| 13, 14 multi-sequence tokens, thread safety | Documented in `llama.h` (first sequence; not thread-safe against a running decode) |
| 15, 16 attribution, checks found fine | Nothing to do |

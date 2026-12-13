# Basalt's mechanisms in the fork (round A, 2026-12)

Written by an AI agent (Claude Opus 5.5) for the fork's owner, on `feat/basalt-port`. Purpose: the fork uses the
mechanisms that Basalt developed for MoE models with experts in host memory, for every model it loads, GGUF or
`.basalt` pack. It also loads Basalt's `.basalt` packs as a second model format. It does not embed Basalt or wrap it.

[Basalt](https://github.com/jesdga95/basalt) is an MIT inference engine for Qwen4-35B-A3B-class models on one
consumer card (v0.7.2, commit `c696074aa19b348df8efcdf2ce5da31f3a61293e`, (c) 2026 Jesús Gulfo). Its code is ported
where it fits the fork as it is, and the fork writes only the glue. [`src/basalt/PORTED.md`](../../src/basalt/PORTED.md)
lists every ported file and its changes, and `NOTICE.md` credits the source.

## What is ported and what is glue

| Part | Ported from Basalt | Glue in the fork |
|---|---|---|
| `.basalt` packs | the pack reader, its JSON reader and its platform file calls (`src/basalt/`) | `src/llama-basalt.cpp`: a view of the pack for the model loader (metadata, tensor table, bytes in place or derived) |
| Hosted MoE | the CPU expert pool and its kernels (`llama-basalt-cpu`, x86-64, C++20), the GPU-host doorbell, `lock_resident` | `GGML_OP_MOE_HOST` (`ggml.h`, CUDA in `ggml-cuda/moe-host.cu`); the host thread `src/llama-moe-host.cpp`; the cache's admitter on a second stream |
| Prefill streaming | the stream-all size (`kStreamAllMin*`, `stream_all_min_for_gbps`); the threaded issue is adapted | the ring of lent cache slots and the issuer thread in `src/llama-moe-cache.cpp`; two more modes of `GGML_OP_MOE_HOST` (wait, done) |

The ported targets build as C++20, as Basalt does; libllama stays C++17, so the headers it includes keep to C++17.

## Loading a `.basalt` pack

`-m model.basalt` loads a pack; the loader recognises it by its magic. A pack is one file, with no splits.

- Most tensors are used in place in the mapped pack. The routed experts are strided views of each layer's expert
  blobs (`[gate | up | down | scales]`, one blob per expert), so ggml reads them without a copy.
- The tensors the pack stores in another form are built in memory while the model loads: the int8 rows as Q8_0
  blocks, the BF16 row scales widened to F32, the per-expert NVFP4 scales from the blob tails, and the MTP block's
  `eh_proj` and its Q2_0 experts.
- The check is a separate pack-to-GGUF converter (not part of this repository): the view's metadata and every
  tensor's bytes equal those of the converted GGUF, except the keys that record the conversion itself. The logits of
  the two loads are identical.
- Sections no tensor reads (the vision tower, the block drafter) are not touched. A pack without a chat template needs
  `--chat-template-file`.

## Hosted MoE op (`--moe-host-op`)

Usage is in [`docs/moe-cache.md`](../moe-cache.md). Design:

- **One split per graph.** Today's path splits a decode graph at each MoE layer that misses the cache. The op keeps
  the graph whole. In mode *publish* it writes the layer's expert ids, and the activations when an expert is not
  resident, to mapped host memory, rings the layer's doorbell, and returns the resident slots and the miss flags. In
  mode *gather* it waits for the host only when the layer had a miss, then merges the host's rows with the device's.
- **The host side** is a thread that runs Basalt's CPU expert pool on the misses (`src/llama-moe-host.cpp`). The
  experts a graph missed enter the cache on a second stream before the next graph. A slot is readable only once its
  upload is done; until then the pool computes that expert.
- **Where it is not supported**, the graph builder keeps today's path: on backends other than CUDA, on builds without
  the pool (not x86-64), on CPUs without AVX2, for layers the pool cannot compute, and for batches of more than 8 tokens. When
  every routed expert is resident, no layer waits for the host.
- The host experts of the hosted layers are locked in RAM (Basalt's `lock_resident`), as Basalt keeps its arena
  resident. The first touch of an unlocked page costs a fault on the critical path.

## Prefill streaming (`--moe-stream`)

Usage is in [`docs/moe-cache.md`](../moe-cache.md). Design:

- **When.** Ubatches of 2,048 tokens or more: Basalt's stream-all size, `kStreamAllMinDefault`. Basalt raises it on
  links slower than 50 GB/s with `stream_all_min_for_gbps`. The fork does not probe the link, which Basalt treats as
  the base size. Smaller ubatches keep today's path, so short prompts do not disturb the cache.
- **The ring.** Each device group lends its last two layers' worth of cache slots as two ring entries. Those experts
  leave the cache, and the slots come back empty at the next graph that does not stream.
- **The graph.** For each projection of a streamed layer, the graph reads views of the ring entry, in expert order,
  behind a *wait* op. The matmuls use the routed ids as they are. A *done* op after the down projection records the
  entry's event, so the issuer can reuse the entry.
- **The issuer** is a thread with its own stream (adapted from Basalt's threaded prefill issue). For each streamed
  layer, in graph order, it waits until the compute has released the entry, copies the layer's experts into it, and
  records the entry's event; the compute stream waits on that event. Cached experts are copied device to device from
  their slots. The others come from host memory, in runs of consecutive experts. An expert whose admission upload is
  not yet done counts as not cached.
- Graphs with stream ops run without CUDA graph capture.
- It is off with the direct-I/O reader, which does not keep the host experts in memory.

**Page-locking.** The copies from host memory reach full link speed only when the mapping is page-locked.
`GGML_CUDA_REGISTER_HOST=1` makes the loader register the retained model mapping with the driver. It stays opt-in for
now, for two reasons. First, it pins the whole mapping (about 29 GB on the pack below). Second, Basalt pairs its pinned
arena with a bound on bus transfers per token, which the fork does not have yet. At ub 4 under `llama-perplexity`,
registration made the hosted decode path slower (admissions then run at full link rate). The server's greedy decode
fixture did not show this. Making it the default belongs with the bus budget in round B.

## Measurements

Card: RTX 5080 (16 GB; page-locked host-to-device copies measured at about 44 GB/s), 64 GB RAM, Windows 11. Model: a Qwen4-35B-A3B NVFP4 `.basalt` pack, loaded natively,
with every routed expert in host memory, an 8,000 MiB MoE cache, 66k context and q8_0 KV. Fixtures: Basalt's own
community fixtures. Decode runs conv, struct and prose: 1,200, up to 8,192 and 1,200 tokens; struct is greedy, the
other two are sampled at temperature 0.6. Prefill runs the 16k and 64k prompts. Basalt v0.7.2 was measured on the
same card with the same fixtures.

**Logits.** Hosted op at ub 4: KLD 0.0116 ± 0.0016 against today's path. That is within the noise yardstick, the CPU
share 0.5 at 0.0101 ± 0.0013. Prefill streaming at ub 2048: KLD 0.0, with the same top token at every position.

**Decode**, tok/s conv / struct / prose, without drafting unless marked:

| Path | conv | struct | prose |
|---|---:|---:|---:|
| Today's path (ub 512) | 60.2 | 85.5 | 72.1 |
| `--moe-host-op` | 74.9 | 100.9 | 88.5 |
| `--moe-host-op`, MTP drafting | 86.7 | 141.5 | 99.4 |
| Basalt v0.7.2 | 294.7 | 695.3 | 239.8 |

**Prefill**, tok/s at 16k / 64k. The cache was warm from the decode fixtures unless marked; the card peak includes
the desktop. The warm runs also had `--moe-host-op`, which takes only batches of up to 8 tokens. Today's path does
not use the cache for large batches, so warm or cold matters only to streaming:

| Path | 16k | 64k | Card peak |
|---|---:|---:|---:|
| Today's path, ub 512 (cold cache) | 415 | 663 | 12,962 MiB |
| Today's path, ub 4096 | 2,321 | 2,354 | 13,947 MiB |
| `--moe-stream`, ub 4096 | 3,525 | 3,490 | 13,931 MiB |
| `--moe-stream`, ub 4096, page-locked | 4,404 | 4,011 | 13,931 MiB |
| `--moe-stream`, ub 4096, page-locked (cold cache) | 3,829 | 4,060 | 13,908 MiB |
| `--moe-stream`, ub 8192 (cold cache) | 1,995 | 2,916 | 15,634 MiB |
| Basalt v0.7.2 | 19,481 | 16,852 | – |

With prefill streaming from 2,048 tokens, decode is unchanged: struct (greedy) runs at 99.5 against 99.9 tok/s. The
sampled fixtures produce different text in each run, so their rates are not comparable within a few percent. Before
the threshold, every ubatch of more than 32 tokens streamed. The decode prompts (38 to 98 tokens) then lent the ring
and copied every expert, and struct fell to 93.1 tok/s.

**What remains.** The fork reaches 20-41 % of Basalt's decode and 23-24 % of its prefill.
- Decode: one row costs about 7.8 ms of GPU compute. Basalt verifies windows of several rows with its draft rule,
  fused launches and an adaptive tier.
- Prefill: most of the gain over the default configuration comes from the larger ubatch; streaming adds 1.5× on top
  (1.7-1.9× page-locked). With page-locked copies the copy stream is no longer the limit. The fork then spends
  230-250 µs per prompt token at ub 4096, against Basalt's 51 µs for everything. Basalt's prefill GEMMs and attention
  are the next lever.

## Not yet ported

- **Round B:** the VRAM budget (`--vram-reserve-mib`), the adaptive tier with heat swaps and its bus budget, elastic KV.
- **Round C:** the draft window and rule, vision lending, parked conversations.

## Reviews

- Round 1 (profiles, MTP draft vocabulary): [`reviews/2026-12-basalt-port--claude-sonnet-5.5.md`](reviews/2026-12-basalt-port--claude-sonnet-5.5.md).

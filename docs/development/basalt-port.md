# Basalt's mechanisms in the fork (rounds A and K, 2026-12)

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
| Basalt's kernels (round K) | the shared CUDA targets, unchanged (`ggml/src/ggml-cuda/basalt/`); Qwen4's `dense_sk` | `ggml/src/ggml-cuda/basalt/CMakeLists.txt` and `glue/core.cu`; the `I8` type with the row scale as a `ggml_mul_mat_ext` operand (`ggml-cuda/basalt-dense.cu`, the CPU's `I8` dot) |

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

**Logits.** Hosted op at ub 4: KLD 0.0116 ± 0.0016 against today's path. The yardstick is today's other way of
computing misses, the CPU share 0.5: 0.0101 ± 0.0013. The two are within each other's noise, but that yardstick is not
exposure-matched: it computed 27.6 % of the misses on the CPU, the hosted op all of them. The CPU share 1.0 computes
every miss on the CPU once the cache is full. Against it, over 2,048 tokens on the build with the review fixes, the
hosted op is at 0.0174 ± 0.0017 and the yardstick at 0.0148 ± 0.0015: 1.2 combined standard errors apart, within
noise. Prefill streaming at ub 2048: KLD 0.0, with the same top token
at every position.

**Decode**, tok/s conv / struct / prose, one run each in one launch series:

| Path | Drafting | conv | struct | prose |
|---|---|---:|---:|---:|
| Today's path (ub 512) | none | 60.2 | 85.5 | 72.1 |
| `--moe-host-op` | none | 74.9 | 100.9 | 88.5 |
| Today's path (ub 512) | MTP | 68.3 | 133.9 | 75.7 |
| `--moe-host-op` | MTP | 86.7 | 141.5 | 99.4 |
| Basalt v0.7.2, its defaults, thinking off | its own | 294.7 | 695.3 | 239.8 |

Flags: common to the fork rows, `-c 67584 -fa on -ctk q8_0 -ctv q8_0 -ngl 99 -fit off -b 2048 -ub 512
--moe-cache-mib 8000` with every routed expert in host memory; MTP is `--spec-type draft-mtp --spec-draft-n-max 3
--spec-draft-n-min 0 --spec-draft-auto`. The hosted op, MTP drafting and the MoE cache are opt-in; ub 512 is the
default.

On the final round A build (the admission bound and the review fixes), the same four runs gave 61.2 / 82.8 / 70.5,
80.4 / 102.9 / 91.5, 65.0 / 128.9 / 77.8 and 90.6 / 132.3 / 95.0. Without drafting the hosted op is no slower. With
MTP, struct fell from 141.5 to 132.3 while the automatic draft length drafted 3,847 tokens against 5,324 before.
Today's path moved by 3-4 % between the two runs with the same drafts. With single runs this is not resolved.

Only struct is a clean pair: it is greedy, and both paths produce the same 7,230 tokens. There the hosted op gains
18 % without drafting and 5.7 % with MTP. conv and prose are sampled at 0.6, so the two paths produced different
text (913 against 1,157 tokens for conv, 902 against 1,026 for prose) with different expert traffic. Their gains,
+23 to +31 %, are indicative only.

**Prefill**, tok/s at 16k / 64k. The cache was warm from the decode fixtures unless marked; the card peak includes
the desktop. The ub 4096 runs also had `--moe-host-op`, which takes only batches of up to 8 tokens. Both paths read
the cache: today's path copies the cached experts of a large batch from their slots, so a warm cache helps it too:

| Path | 16k | 64k | Card peak |
|---|---:|---:|---:|
| Today's path, ub 512 (cold cache) | 415 | 663 | 12,962 MiB |
| Today's path, ub 512 | 632 | 733 | 12,974 MiB |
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
- Prefill: against today's path at ub 512 with a warm cache, the best row is 7.0× / 5.5×. Most of that gain comes
  from the larger ubatch; streaming adds 1.5× on top (1.7-1.9× page-locked). With page-locked copies the copy stream is no longer the limit. The fork then spends
  230-250 µs per prompt token at ub 4096, against Basalt's 51 µs for everything. Basalt's prefill GEMMs and attention
  are the next lever.

## A GGUF model: Qwen3.6-35B-A3B Q8_0

The mechanisms are not specific to packs. The check model is a plain GGUF: Qwen3.6-35B-A3B Q8_0 (36.9 GB,
`qwen35moe`, 40 MoE layers of 256 experts of 3.3 MB). Settings as above: every routed expert in host memory, an
8,000 MiB cache (2,508 slots, 23 % of the experts).

**Logits.**
- Hosted op at ub 4: KLD 0.00212 ± 0.00033 against today's path, against 0.00211 ± 0.00032 for the CPU share 0.5
  (1,024 tokens). Against the exposure-matched CPU share 1.0 over 2,048 tokens: 0.00476 ± 0.00050 against
  0.00572 ± 0.00073. All 40 layers are hosted. Prompt eval at ub 4 runs at 150 against 105 tok/s.
- Prefill streaming: KLD 0.0044 at ub 2048 (two graphs) and 0.0053 at ub 4096 (one graph, every layer streamed).
  This is a kernel difference, not a data difference:
  - With `GGML_CUDA_DISABLE_FUSION=1` on both sides, the streamed logits are identical to today's path at both sizes
    (KLD against today's fused path 0.00535 for both, with the same maximum).
  - Today's path runs 122 graph splits per ubatch, streaming 2. The scheduler starts a split at each matmul whose
    weight is a host weight tensor, so today's path cannot use the fused gate/up/GLU MMQ kernel that Q8_0 has. The
    streamed matmuls read device memory and stay in one split, so they fuse.
  - The fused kernel accumulates in another order. On this model that moves the logits by about as much as turning
    today's own fusions off (KLD 0.0054). Perplexity: 5.757 (today's path), 5.766 (streaming), 5.745 (no fusion),
    each ± 0.30.
  - The NVFP4 pack takes neither fused kernel, so its streaming KLD is 0.0.

**Speed**, Basalt's fixtures as above, every run at ub 4096 (the hosted op takes only batches of up to 8 tokens), one
run each in one launch series. Decode in tok/s conv / struct / prose, prefill in tok/s at 16k / 64k:

| Configuration (added flag) | conv | struct | prose | Prefill 16k | 64k | Card peak |
|---|---:|---:|---:|---:|---:|---:|
| Today's path, ub 4096 (common flags only) | 34.9 | 25.4 | 46.2 | 1,459 | 1,512 | 13,097 MiB |
| + hosted op (`--moe-host-op`) | 67.2 | 68.2 | 68.1 | 1,484 | 1,547 | 13,093 MiB |
| + prefill streaming (`--moe-stream`) | 63.7 | 68.6 | 71.0 | 1,626 | 1,774 | 13,203 MiB |

Common flags: `-c 67584 -fa on -ctk q8_0 -ctv q8_0 -ngl 99 -fit off --moe-cache-mib 8000` with every routed expert in
host memory (`-ot blk\.[0-9]+\.ffn_(gate|up|down)_exps\.weight=CPU`) and `-b 4096 -ub 4096`. None of these is a
default: the hosted op, streaming and the MoE cache are opt-in, and the default ubatch is 512 (not measured on this
model). Page-locking (`GGML_CUDA_REGISTER_HOST=1`) is off in all three rows.

- Decode: struct is greedy and all three runs produce the same 7,230 tokens, so it is the clean pair: the hosted op
  runs it 2.7× as fast. Over all three fixtures, decode rises from 27.8 to 68.1 tok/s (2.4×). conv and prose are
  sampled, so their texts differ (1,048 / 1,156 / 1,082 and 1,189 / 1,051 / 1,199 tokens).
- Before the admission bound below, the hosted decode on this model ran at 46.8 / 44.2 / 53.8 tok/s. The bound is
  the only decode-side change between the two builds. The likely cause is the admitter's copies from pageable host
  memory, which take the memory bandwidth the expert pool needs.
- Prefill streaming adds 11 % / 17 %, against 1.5× on the pack. Today's path already copies each host expert
  matmul's weights to the card at this size; streaming overlaps those copies with compute. This model has 1.9× the
  pack's expert bytes, copied from pageable memory, so the copies likely dominate and leave less compute to hide them
  behind. Page-locking (round B) will tell.
- Prompt evals of the decode fixtures (19 to 98 tokens) take 0.7 to 1.6 s with the hosted op and 0.8 to 4.0 s on
  today's path.

**A port bug the check found.** Basalt's `lock_resident` raised the working-set minimum by the region plus 512 MiB on
every call. The hosted MoE locks one range per expert tensor: 40 on the pack, 120 on this GGUF. The hard minimum then
reached about 60 GiB of 64 GiB, and the first graph failed with CUDA out of memory. The port now adds the margin
once, and `unlock_resident` lowers the minimum again (both marked in `memory.cpp` and listed in `PORTED.md`).

**A glue bug the check found.** On this model the hosted graphs miss more experts than the link can admit per token
(about 52 ms per admission batch against 22 ms per token). The admission queue had no bound, so it grew during a long
generation, and the next prompt waited for all of it: 210 s for 15 tokens after a 7,230-token answer. The queue now
holds at most two batches; the misses of the graphs beyond are not admitted. On the pack the prompt evals had stayed
at 0.4-1.4 s, and its decode without drafting is no slower with the bound (above).

## Round K: Basalt's kernels in ggml-cuda

Round K puts Basalt's GPU kernels behind ggml's own ops. Nothing keys on the model's architecture: a ggml op goes to a
Basalt kernel by its weight type and shape, so a GGUF model with those types uses it as well as a `.basalt` pack.
Basalt's shared kernel layer (the targets `kernels`, `kernels_tile`, `window_gemm`, `fp8_tma`, `mmq` and the prompt
GEMMs in `src/prefill`) comes first. Kernels that Basalt wrote for Qwen4 alone (`models/qwen4exp`) are used only where
the shared layer has no equivalent, and are named so in every table below.

### K0: the shared targets, built beside ggml-cuda

Basalt's shared CUDA sources are in `ggml/src/ggml-cuda/basalt/` at Basalt's own paths, unchanged but for a provenance
header (148 files; `src/basalt/PORTED.md` lists them). `ggml/src/ggml-cuda/basalt/CMakeLists.txt` builds them as
Basalt's own targets, with Basalt's architecture and per-file flags, as C++20 static libraries that ggml-cuda links.

- **When they are built.** Basalt needs CUDA 13.0 or newer and a compute capability 12.0 or 12.1 (Blackwell consumer
  cards). The targets are built when the build's architectures include 120 or 121 and the toolkit is 13.0 or newer;
  otherwise they are absent and every op keeps ggml-cuda's own kernel. HIP and MUSA builds never build them.
- **What they need from Basalt's core.** One function: `basalt::core::plan_sms`, the multiprocessor count that sizes
  Basalt's persistent grids. The fork supplies it as glue (`glue/core.cu`, Basalt's two functions copied unchanged).
  The core headers the kernels include (`device.hpp`, `diag.hpp`, `on_device.hpp`) are header-only apart from that
  function. Basalt's pinned-memory and load-plan code is not needed. From ggml, Basalt's `mmq` calls
  `ggml_type_size`, `ggml_blck_size` and `ggml_type_name`, which the fork's `ggml-base` supplies (same type ids and
  block sizes).
- **Names shared with ggml-cuda.** Basalt's `mmq` is ggml-cuda's MMQ as Basalt carries it, and keeps ggml-cuda's
  names for its host helpers and their types (`ggml_cuda_info`, `ggml_backend_cuda_context`, `ggml_cuda_pool` and six
  more), with other layouts. Linked into one library, a duplicate inline member or vtable would be merged with
  ggml-cuda's without an error. The `mmq` target compiles these names with a `basalt_` prefix (compile definitions;
  the files stay unchanged). The list is every global symbol both sets of objects define, read from the built objects.
- **Link check.** `--target ggml-basalt-link-check` links every object of every target into one program, so a symbol
  that no target or glue defines fails the link by name. It is not part of the default build.
- **What is left out.** `src/ngram/ple_reader.cpp` (part of Basalt's `kernels` target): a host-side file reader for
  Basalt's own model files, which the fork reads its own way.

### K1, step 1: the int8 decode projections (`dense_sk`, Qwen4-specific)

The Swift pack stores its dense projections as int8 rows with one FP32 scale per row. Before this step the loader
rebuilt them as Q8_0 blocks and a separate scale multiply (`ggml_mul_mat` then `ggml_mul`). Now they load as a new ggml
type, `I8` (plain row-major int8), and `ggml_mul_mat_ext` takes the row scale as an operand. On CUDA it runs
Basalt's `dense_sk` with the scale folded in. The CPU computes the same op, so `test-backend-ops` checks it.

`dense_sk` is in Basalt's Qwen4 directory. Basalt's shared layer has an equivalent, `native_i8row_mmvq` in
`native_mmvq.cu`, which K1 moves this op to once the shared targets are wired (the comparison will be in this
section).

| Measure (the pack, `--moe-host-op`, RTX 5080) | Before (Q8_0 + scale) | After (`I8` on `dense_sk`) | Code |
|---|---:|---:|---|
| Kernels per decode token | 3,042.1 | 2,829.5 | Qwen4-specific |
| int8 GEMV time per token | 2.53 ms | 2.50 ms | Qwen4-specific |
| Row-scale kernels per token | 415, 0.73 ms | 203, 0.35 ms (the int8 rows' 211 are gone; the rest follow other weight types) | Qwen4-specific |
| Decode, graph trace | 74.9 tok/s | 77.0 tok/s (+2.8 %) | Qwen4-specific |
| Prefill, 16k prompt | 1,627 ms per 1k tokens | 1,624 ms per 1k tokens | (not used in prefill) |
| Derived tensors built at load | 2,216.9 MiB | 320.3 MiB | glue |

Per shape the GEMVs take the same time (rows 8192: 0.870 → 0.860 ms; the output head: 0.600 → 0.588 ms; rows 2048:
0.458 → 0.480 ms; rows 4096: 0.357 → 0.332 ms; rows 512: 0.247 → 0.242 ms per token). The gain is the scale kernels
and the launches they took. Flag: none, on by default for a pack's int8 rows; `LLAMA_BASALT_INT8_AS_Q8_0=1` restores
the Q8_0 form.

**Quality.** The I8 form against the Q8_0 form on the pack (`llama-perplexity` KLD, the Q8_0 form as base, two runs
identical), beside the same measure for a change that only reorders float sums, ggml-cuda's fusions turned off
(`GGML_CUDA_DISABLE_FUSION=1`):

| ubatch | I8 against Q8_0 | Q8_0, fusions off, against Q8_0 | I8, fusions off, against Q8_0 | Same top token (I8) |
|---|---:|---:|---:|---:|
| 4 (decode-like) | 0.0172 ± 0.0032 | 0.0124 ± 0.0020 | 0.0149 ± 0.0022 | 94.5 % |
| 512 (prompt) | 0.0253 ± 0.0025 | 0.0202 ± 0.0015 | 0.0248 ± 0.0027 | 94.1 % |

The pack's MoE routing turns float-order changes into KLD of 0.01-0.02. I8 is 1.3 and 1.7 standard errors above the
fusions-off yardstick, within noise. `test-basalt-dense` shows the kernels are not the cause: with the same int8 codes
and the same q8_1 activations, both forms match a double-precision reference.

- **1 to 8 columns:** both forms are within 8.4e-8 relative RMS of the reference and within 1.9e-7 of each other.
- **Wider:** ggml-cuda takes MMQ for Q8_0, which keeps the activation scale as float. `dense_sk` rounds it to half as
  mmvq does, so the two forms then differ by about 2e-4. Each is within 8e-6 of the reference for its own scale.

Tests: `test-backend-ops -o MUL_MAT` (14 `I8` cases against the CPU), `test-basalt-view` (every tensor of the pack's
view equals the converted GGUF's, the `I8` tensors included), `test-moe-host`, and `test-basalt-dense` (above).

### K1, step 2: FP8 decode products on `window_gemm` (shared)

`MUL_MAT` with FP8 E4M3 weights (the pack's hyper-connection projections), F32 activations and 1 to 16 columns runs
on Basalt's `window_gemm` (target `window_gemm`), the weight scale (per tensor or per row) folded in. The conditions:
K a multiple of 128, rows a multiple of 16, and at least one 16-row tile per SM. The last one is from the
measurement: `window_gemm` keeps the whole K in each block, so its blocks are the 16-row tiles. On the pack's
`hc` up projection (K 256 into 8192 rows) it takes 4.0 µs per call against 16.6 µs for ggml-cuda's
`mul_mat_vec_f`, but on the `hc` down projection (K 8192 into 256 rows, 16 blocks) 7.2 µs against 6.8 µs, so that
shape stays on ggml-cuda. Any model with FP8 E4M3 weights of these shapes takes it. Off switch:
`GGML_CUDA_BASALT_OFF=wgemm`.

### K1, step 3: routed experts on `native_expert_grouped` (shared) and the MoE cache's blob banks

At up to 16 tokens, ggml's routed-expert chain (`MUL_MAT_ID` gate, `MUL_MAT_ID` up, `GLU`, `MUL_MAT_ID` down) runs as
one call of Basalt's grouped expert kernel (`native_expert_grouped` in `iq_kernels.cu`, target `kernels`). That one
call does gate, up, the activation, the requantization and down for every selected expert. The kernel reads Basalt's
native expert blob: an expert's gate rows, up rows and down rows one after another, and for a NVFP4 gate a 16-byte
tail with the three weight scales. The matcher (`ggml-cuda/basalt-experts.cu`) recognises the chain from the graph and
the blob layout from the weights' views. It does not look at the architecture.

- **A `.basalt` pack** stores its experts as such blobs, so its expert tensors are already views of the right layout.
- **The MoE cache** now stores each slot as one blob in that layout when a layer's experts are separate gate, up and
  down tensors of types the kernel takes, and the three banks are strided views of it. ggml-cuda's own kernels read
  the banks as before; in prefill (more than 16 tokens) they still do the work. This is what brings the kernel to
  GGUF models: a GGUF whose routed experts sit on the host with a MoE cache gets it. `LLAMA_MOE_CACHE_BLOBS=0`
  restores one bank per tensor. A pack's host blobs are uploaded as one copy per expert.
- **The slot stride** is a whole number of 16 bytes (Basalt's alignment) and of every expert tensor's block, because
  ggml-cuda's expert kernels count `nb[2]` in blocks. `test-backend-ops` found the first version, rounded for the
  gate's block only, reading the wrong rows on ggml-cuda's path.
- **Glue:** the matcher, Basalt's q8_1 quantizer on the tokens, and a plan kernel that groups the (token, slot) pairs
  by expert as Basalt's `moe_plan` does, for any number of experts (`moe_plan` takes at most 256; a cache bank has
  more slots).

What the chain must look like, and what keeps ggml-cuda's path:

| Property | Taken | Kept on ggml-cuda |
|---|---|---|
| Expert tensors | separate gate, up, down, views of one blob per expert (pack, or the MoE cache's banks) | merged `gate_up` tensors; experts resident on the card as separate GGUF tensors (no cache) |
| Weight types | Q5_0, Q8_0, Q2_K-Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, MXFP4, NVFP4, Q2_0; down also Q5_1, IQ4_NL | the fork's own types (TQ, Prism, Turbo), FP8, BF16/F16/F32 |
| Gate/up types | equal; IQ2_S gate with IQ2_XXS up at n_embd 2560 (Basalt's `gu2` kernels) | other mixes |
| Activation | SwiGLU, GEGLU (split, not swapped) | SwiGLU-OAI, clamped SwiGLU (a later step), expert biases (an op between the products) |
| Shape | n_embd a multiple of 256, n_ff a multiple of the down type's block, up to 16 tokens and 1,024 (token, slot) pairs | prefill |
| Scales | none, or one per expert for NVFP4 (the blob's tail holds the same values) | activation scales, per-row weight scales |
| Activation precision | q8_1 (ggml's default and `GGML_PREC_Q8`) | `GGML_PREC_Q4` (FP4 activations), higher precisions |

#### Steps 2 and 3 measured (the pack, one build, `--moe-host-op`, no drafting, RTX 5080)

Basalt's community fixtures (thinking off), decode in tokens per second, one server per row in this order, the first
and third rows repeated at the end. Rows build up from round K's mechanisms off; each names what it switches.

| Row | Environment | conv | struct | prose | Decode | Prefill 16k | Card peak | Code |
|---|---|---:|---:|---:|---:|---:|---:|---|
| K mechanisms off (step 1 state) | `GGML_CUDA_BASALT_OFF=all` | 92.5 / 92.2 | 112.6 / 113.0 | 98.3 / 99.1 | 108.0 / 108.7 | 652 / 653 | 13,096 MiB | |
| + `window_gemm` (step 2) | `GGML_CUDA_BASALT_OFF=experts` | 96.9 | 118.9 | 103.8 | 113.8 (+5.0 %) | 649 | 13,096 MiB | shared |
| + grouped experts (step 3, the default) | none | 96.9 / 97.9 | 121.4 / 122.3 | 104.0 / 105.2 | 115.8 / 116.9 (+7.4 %) | 646 / 643 | 13,104 MiB | shared |
| Off, one bank per tensor (before step 3) | `GGML_CUDA_BASALT_OFF=all`, `LLAMA_MOE_CACHE_BLOBS=0` | 84.0 | 110.3 | 95.5 | 105.0 | 650 | 13,096 MiB | |

Both mechanisms are on by default. The blob banks alone (row 1 against row 4) are 3 % faster in decode: a pack's
expert is uploaded in one copy instead of three plus its scales. Prefill is unchanged (more than 16 tokens takes
ggml-cuda's path on the same banks). The card peak does not move.

**Quality** (`llama-perplexity` KLD at ubatch 4, 512 context, 2 chunks, experts on the host; base: the same build
with round K's mechanisms off):

| Arm | Swift pack | Qwen3.6-35B-A3B Q8_0 GGUF | Same top (Swift / Q8_0) |
|---|---:|---:|---:|
| Base again (determinism) | 0 | 0 | 100 % / 100 % |
| One bank per tensor (`LLAMA_MOE_CACHE_BLOBS=0`) | 0 | 0 | 100 % / 100 % |
| `window_gemm` only | 0.0130 ± 0.0015 | (no FP8 weights) | 94.7 % |
| Both (the default) | 0.0145 ± 0.0021 | 0.0021 ± 0.0004 | 94.5 % / 98.4 % |
| Yardstick: base with ggml-cuda's fusions off | 0.0106 ± 0.0015 | 0.0023 ± 0.0003 | 94.5 % / 98.0 % |

Both mechanisms are within noise of the yardstick (+1.5 SE on the pack, below it on the GGUF). The blob layout alone
changes no bit. On the GGUF the grouped kernel ran on the MoE cache's banks (its log line names Q8_0 gate, up and
down).

Tests: `test-backend-ops -o MOE_BLOB` (80 cases against the CPU: each of the 18 types the kernel takes, at 1, 16 and
17 tokens; the down-only types in five recipe mixes; a gate/up mix at n_embd 2560 and 512; GEGLU; the 35B-A3B shape
for NVFP4, Q8_0 and IQ3_XXS), `test-backend-ops -o MUL_MAT -p type_a=f8_e4m3` (162 cases), `test-moe-host`.

By model family: the Qwen4 pack (NVFP4) and Qwen3.6-35B-A3B Q8_0 (MoE cache) are measured above. A `qwen4exp` GGUF
with IQ2/IQ3 gate and up and IQ4_NL/Q2_0 down (n_embd 2560, n_ff 640) meets every property too, as do other GGUF MoE
models with separate SwiGLU experts of these types behind a MoE cache. Models stored in the fork's own low-rank types
(merged `gate_up`, S1_32) do not. gpt-oss does not (expert biases, SwiGLU-OAI), and neither do models whose experts fit
on the card without a cache (separate tensors). Off switch:
`GGML_CUDA_BASALT_OFF=experts`; `GGML_CUDA_BASALT_LOG=1` prints one line when it runs.

## Not yet ported

- **Round B:** the VRAM budget (`--vram-reserve-mib`), the adaptive tier with heat swaps and its bus budget, elastic KV.
- **Round C:** the draft window and rule, vision lending, parked conversations.

## Reviews

- Round 1 (profiles, MTP draft vocabulary): [`reviews/2026-12-basalt-port--claude-sonnet-5.5.md`](reviews/2026-12-basalt-port--claude-sonnet-5.5.md).
- Round A (native load, hosted MoE op, prefill streaming): [`reviews/2026-12-basalt-port-round-a--claude-sonnet-5.5.md`](reviews/2026-12-basalt-port-round-a--claude-sonnet-5.5.md).
  What was done with each finding is listed in the commits that follow it.

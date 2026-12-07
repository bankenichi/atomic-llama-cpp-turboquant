# Flash-Next runtime round (2026-12)

Written by an AI agent (Claude Opus 5.5) on `fix/flash-next-runtime-2612` from `main` `aa93be10b`. Purpose: run
Qwen3.8-Flash-Next (`qwen4exp`) with 0.67-bpw binary-factor experts and its compressed MTP draft head at a 128k
deployment setting with a stable draft speed, and fix the defects listed below. GPU runs on the RTX 5080 class card
(16 GB, Windows) unless named otherwise.

## Draft steps 10x slower in some launches: draft memory placed in shared system memory

**Symptom.** The same `llama-server` command (Flash-Next, every expert on the card, the MTP head as a draft-mtp
context from a separate head GGUF, n_max 3, 16k context) drafted at about 5-6 ms per 3-step draft call in some
launches and at 53-57 ms in others; within one launch the time was fixed, and a whole series of launches tended to
fall the same way. The trunk alone decoded at the same speed (93 tokens/s) in every launch.

**What it is not.** GPU op timing (`GGML_CUDA_OP_TIMING`) found no slow kernel class; clocks, P-state and power were
the same. CPU threads: the server ran 24 CPU threads (one per physical core of a hybrid CPU) on the 16 logical CPUs its
scheduler allowed, which looked like a barrier-stall candidate (a slow draft step was 1.9 ms of work plus about one
Windows scheduler quantum). Measured, it is not the cause: in a slow series the draft call took 53-57 ms at 24, 8 and
1 draft threads, with and without 8 busy processes beside the server, while the trunk alone kept 93 tokens/s under
that load.

**What it is.** The server process's GPU memory, read from Windows' per-process counters
(`GPU Process Memory\Dedicated Usage` and `Shared Usage`): while decoding, every slow launch measured (12, 52-57 ms a draft call) had 382
MiB of shared GPU memory, every fast one 318 MiB (10, 5.3-7.7 ms) or 190 MiB (4, 3.6-3.8 ms), with the same buffers in the log; 190 MiB is the pinned host buffers alone,
so the slow launches had 192 MiB of their device memory in system memory and the "fast" 5.5 ms launches 128 MiB. The draft context's allocations come last at load, when the card is nearly full (about 1,040 MiB
free before its 835 MiB of weights, cache and compute buffer, then the contexts' CUDA pools grow); under Windows' video
memory manager an allocation that does not fit the process's budget is placed in shared system memory instead of
failing (the NVIDIA driver's default "sysmem fallback"), and every kernel that touches it then reads over the bus.
Whether it still fitted depended on how much VRAM the other processes (the desktop) held resident at the time, a
matter of tens of MiB; nothing in the server's own log differed.

**Induced, and removed.** The same command, launch by launch (draft ms per 3-step call; the process's shared GPU
memory at ready and while decoding):

| launch | draft call | shared MiB |
|---|---:|---:|
| as is | 52.2 ms | 296 / 382 |
| 8k context instead of 16k (about 70 MiB less) | 5.5 ms | 232 / 318 |
| a second process holding 256 MiB of VRAM first | 54.5 ms | 296 / 382 |
| 8k context, 256 MiB held | 54.7 ms | 296 / 382 |
| 512 MiB held | 54.6 ms | 296 / 382 |
| 8k context, after the desktop had shrunk to 689 MiB | 3.6 ms | 104 / 190 |
| as is, the same | 3.6 ms | 104 / 190 |

Three levels: everything on the card (shared memory = the pinned host buffers only, 104 MiB): 3.6 ms per draft call
and 151 tokens/s; 128 MiB of the draft's memory in shared memory: 5.5 ms; 192 MiB: 52-57 ms and 38-41 tokens/s.
Taking 256 MiB of VRAM away makes a fast setup slow, giving 70 MiB back makes a slow one fast; the CPU had no effect.
With the placement check below, the 512 MiB case logs "device allocation of 789.0 MiB on CUDA0: the device's free
memory dropped by only 269.6 MiB (0.0 MiB left): the driver placed it in shared system memory ..." (the separate
head's weights), and its cache and compute buffer.

**Fix.** (1) Nothing reported the placement. `ggml-cuda` now checks every device allocation of 4 MiB or more on
Windows (`cudaMalloc` buffers and CUDA pool growth): an allocation larger than the free memory reported before it must
still lower the free memory by about its size; when it lowers it by less than half of its size the allocation went to
system memory and a warning says so, with what to do (leave more device memory free, or set the driver's sysmem fallback policy to prefer no fallback, which makes
such an allocation fail instead of silently slowing every kernel that uses it). The check sees placements at
allocation time only; the video memory manager can also move memory later, which Windows' per-process counters show.
(2) The deployment the head was built for shares the trunk's LM head and embedding (the MTP block inside the model's
own GGUF, no separate head file): no second LM head copy (417 MiB) and no separate draft model buffer. At 128k (q4_0
cache with the exact tail, trunk ubatch 256, draft cache q4_0, draft ubatch 128, n_max 3) three launches drafted at
3.63-3.64 ms per call and decoded at 153.8-154.9 tokens/s against 109.6 without the head, with the process at 14.36 GB
dedicated and only its pinned host buffers in shared memory. Its margin is thin: about 1 GB free beside a 0.7 GB
desktop; a desktop holding 1.75 GB would leave none, and the slow mode could return (the check above then says so).

Also changed on the way (they were the first hypothesis; kept on their own merits): the default CPU thread count
counts only the physical cores in the process affinity mask (Windows, single processor group: 24 unrestricted, 8 under
the 16 performance-core CPUs), and `--threads-draft` / `--threads-batch-draft` apply to a draft context on the target
model (an embedded MTP head) too, which used to keep the target's thread count. The message of the commit that made
these changes (`0b9d7a5f5`) names them as the cause of the slow draft steps; the measurement above refutes that.

## Qwen3.6 MTP: drafting step 2+ read the wrong state

`src/models/qwen35moe.cpp`'s `graph_mtp` published every row of the ubatch as `t_h_nextn`. The draft-mtp context sets
masked nextn extraction, and `llama_context` then copies the first `n_outputs` rows: in a decode whose output row is
not its first row (the deferred catch-up rows decoded with the first draft row) the next draft step continued from
the first catch-up row's state. Fixed as `qwen35` and `qwen4exp` do it: under masked extraction `t_h_nextn` is
`get_rows(cur, out_ids)`. Regression test `test-mtp-nextn-rows` (CTest, on the random MTP models of
`test-llama-archs --mtp`): a batch of 6 positions with outputs at rows 2 and 5 in a masked and an unmasked MTP context;
the masked rows must equal the unmasked output rows. It fails on `qwen35moe` before the fix (relative difference
1.75) and passes on both models after (0).

## Chained MTP drafts (`LLAMA_MTP_CHAIN=1`) for qwen4exp: not supported, by design for now

`llama_context::mtp_chain_support()` accepts only `qwen35` (dense Qwen3.5) MTP contexts with one plain KV cache.
`qwen35`'s `graph_mtp::build_chain` builds all draft steps in one graph by slicing, per step, the ubatch's positions,
KV indices and mask rows and by attending over the KV prefix a step would see. Flash-Next's head cannot reuse it:
its memory is the hybrid index memory (attention cache plus the QSA indexer pool, `llm_graph_input_kpool`) and its
attention selects keys through the indexer (top-k over compressed keys) inside `build_layer_attn`, whose inputs are
built for the whole ubatch; a chain needs per-step slices of the indexer pool, its compression boundaries and the
selection masks, plus the hyper-connection state (4 x 2560) as the step-to-step carry and the routed experts. That is
a separate graph of several hundred lines with its own tests, and its gain is bounded by the host round trips it
removes: a whole draft step (head layer, the LM head and the step's host round trip, with CUDA graphs) takes about
1.2 ms with everything on the card (3.6 ms per 3-step call, also on the deployment's own file), against about 14 ms for
the 4-token verify, so even a chain with no host cost at all saves at most a few milliseconds of a ~17 ms
draft-and-verify cycle. The refusal
stays (the server logs "MTP chained drafts off: not supported by this context (qwen35 single head, flash attention,
plain KV cache)"), with this reason.

## Review items of the convergence follow-ups

See [`upstream-convergence-2026-12.md`](upstream-convergence-2026-12.md), section "Follow-ups (review round 3)".

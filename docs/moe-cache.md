# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |
| `--moe-cache-profile FNAME` | warm start: fill the cache before the first token with the experts this profile uses most (default: none, the cache starts empty) |
| `--moe-cache-profile-save FNAME` | at exit, write the share of the session's tokens that selected each expert, merged with the loaded profile (default: none) |
| `--moe-host-op` | batches of up to 8 tokens compute the missed experts on a host thread with Basalt's CPU expert pool, in the same split as the cached ones (default: off) [EXPERIMENTAL] |
| `--moe-stream` | prompt ubatches of 2,048 tokens or more read each layer's experts from a ring of cache slots that a second stream fills ahead of the layer (default: off) [EXPERIMENTAL] |

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`, but not when they are mmap'd (the default). The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file. So when the mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O (`O_DIRECT` on Linux, unbuffered overlapped reads on Windows) on 8 threads into a ring of pinned slots (64 MiB per GPU), and uploads each slot as soon as its read is done, so that the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to experts that are mmap'd (the default load mode). Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap, `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O whatever the model size.

## Warm start from an expert profile

An empty cache misses most experts for the first few hundred tokens. `--moe-cache-profile FNAME` fills it at load time with the experts a profile says are used most, so the first tokens already hit. Both profile options need the cache (`--moe-cache-mib`). Each filled expert starts with the recency/frequency score (CRF) its profile share predicts: the steady value for an expert selected by that share of the tokens. Its class is set by that score, so an entry the session does not use ages out 2^class times more slowly than a fresh entry of class 0. That is class 2 or 3 (4 to 8 times) for a ranking of 256 experts with 8 used, and up to class 7 for an expert that a learned profile shows in most tokens. The fill reads the experts from the model files once, in file order. When they are in the page cache, this adds a few seconds to the load. When they are not, it adds the time to read the cache's size from the disk (minutes on a hard disk), and the direct-I/O reader is not used for it.

Three profile formats are read (`src/llama-moe-profile.h`):

- **Learned frequencies**, written by `--moe-cache-profile-save FNAME` at exit. For each layer, the file holds the share of its tokens that selected each expert, and the number of tokens behind it. Only tokens in cache lookups count, which means ubatches of up to 32 tokens: decoding, drafts and short prompts, not long prompt batches. When a profile was loaded, the saved one merges both, weighted by their tokens. The weight is capped at 2^20 per layer, so later sessions still move it. Give both arguments the same learned file to keep learning across sessions. If the loaded file is a ranking, the save replaces it with learned frequencies, and the log warns. Two servers saving to the same file keep only the last one's update.
- **A ranking**: Basalt's v1 `.prof` files or Strata's `STRP` files.
  - v1 layout: `u32` version 1, layers, experts, n, n; then n `(u16 layer, u16 expert)` from the most used down; then n `u32` ranks.
  - `STRP` layout: see `common/expert-profile.h`. These files may rank only part of the experts.

  A ranking has no frequencies. The share is taken to fall linearly with the rank over all experts of all layers, from twice the mean (`n_used/n_expert`) to 0. When a learned profile is saved on top of a ranking, the ranking counts as 256 tokens per layer. A ranking in plain layer order (layer 0's experts, then layer 1's, ...) carries no routing information and is not used. This is checked over at least one layer's worth of entries.

A profile must have the model's number of experts per layer. Layers past the profile's start empty. When the layer count matches neither the model's (a learned file) nor the model's without its NextN blocks (a ranking), the log warns that the profile may be for another model. A missing file starts the cache empty (the first session of a learned profile). A malformed one stops the load.

At exit, the log gives the hit rate of the first 256 lookups (ubatch of 8 tokens or fewer) of each layer, cold or warm, next to the totals. `scripts/moe-cache-tune.py` and the `LLAMA_MOE_CACHE_TRACE` simulator start from an empty cache, so they do not model the warm start.

## Hosted MoE (`--moe-host-op`)

Without it, a decode token whose experts miss the cache splits the graph at each MoE layer: the device stops, the misses are uploaded or computed on the CPU, and the next split starts. With `--moe-host-op`, batches of up to 8 tokens keep one split per graph. In each cached layer, the op `GGML_OP_MOE_HOST` writes the layer's expert ids, and the activations when an expert is not resident, to mapped host memory and rings a doorbell. A host thread computes the missed experts with Basalt's CPU expert pool while the device computes the cached ones, and the device waits for the host rows only in layers that had a miss. The experts missed by a graph enter the cache on a second stream before the next graph; until an upload is done, the pool keeps computing that expert. At most two admission batches wait for the link: when the graphs miss more than it uploads per graph, the misses of the graphs beyond are not admitted (the exit log counts them), so a prompt after a long generation does not wait for a backlog. The host experts of the hosted layers are locked in RAM as Basalt locks its arena.

- A layer takes the op when its experts are plain SwiGLU without biases, clamps, input scales or LoRA, in a type the pool computes: Q5_0, Q5_1, Q8_0, the K-quants Q2_K to Q6_K, the IQ types, MXFP4, and NVFP4 when the experts are a `.basalt` pack's blobs (their scales are in the blob's tail). The log names each layer that does not, and why.
- The pool needs an x86-64 build with AVX2. The CUDA backend implements the op; on other backends the graph keeps the split path.
- Prompt ubatches of more than 8 tokens keep the existing path (or `--moe-stream`).

## Prefill streaming (`--moe-stream`)

Without it, a prompt ubatch that the cache does not take copies every used host expert to the device, one tensor at a time, on the compute stream. With `--moe-stream`, ubatches of 2,048 tokens or more (Basalt's stream-all size) read each cached layer's experts from a ring instead. Each device group lends two layers' worth of its cache slots as the ring. An issuer thread copies layer `l + 1`'s experts into the free ring entry on a second stream while layer `l` computes: the cached experts from their slots (device to device), the others from host memory. The matmuls read the ring with the routed ids: the same bytes and the same math as the existing path. The logits are identical when both paths run the same kernels, as on a Basalt pack, or on any model with `GGML_CUDA_DISABLE_FUSION=1`. They can differ slightly where a type has a fused gate/up/GLU kernel (Q8_0, for example). The existing path runs each matmul on a host expert tensor in its own graph split, so it cannot fuse them; a streamed layer reads device memory and can. Smaller ubatches keep the existing path, and the lent slots return to the cache at the next one.

- Use a large ubatch (`-b 4096 -ub 4096`): each ubatch moves every expert of every layer once, so the copy cost per token falls with the ubatch size. On a 16 GB card, 8,192 did not help over 4,096 and nearly filled the card.
- The copies from host memory run at full link speed only when the host experts are page-locked: `GGML_CUDA_REGISTER_HOST=1` registers the model mapping with the driver. That pins all of it (RAM the system can no longer page out), so it stays opt-in. Without it, the copies are staged through the driver's pageable path. Measurements and the reasons: [`docs/development/basalt-port.md`](development/basalt-port.md).
- It needs a device with events and a cache of at least three layers' worth of experts (the ring plus one layer for decode). It is off with the direct-I/O reader, which does not keep the host experts in memory.

## Picking the arguments

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.

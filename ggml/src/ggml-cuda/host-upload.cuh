// Port (round K3, D3 of the Basalt port): the small host inputs of a scheduler split in one kernel launch. The kernel is
// Basalt's copy_i32_segs_from_mapped (basalt/src/kernels/cuda/elementwise.cu, MIT; see src/basalt/PORTED.md): every
// unit of every segment is read by its own thread from pinned host memory through unified addressing, so the launch
// costs one round trip over the link instead of one copy call per input. The glue (the byte-sized units, the entry
// point the scheduler finds by name) is written for the fork. Written by an AI agent (Claude Opus 5.5).
#pragma once

#include "common.cuh"

// ggml_backend_host_upload_batch, found with ggml_backend_reg_get_proc_address: n copies from host memory of the device's
// host buffer type into device memory of this backend, queued on its stream. False (nothing queued) when the device has no
// unified addressing; the caller then copies each input itself.
bool ggml_backend_cuda_host_upload_batch(ggml_backend_t backend, int n, void * const * dst, const void * const * src,
                                         const size_t * nbytes);

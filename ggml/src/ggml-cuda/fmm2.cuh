#pragma once

// Muse-Glimmer global (NoPE) layer FMM-2: streaming spherical cluster index + multi-phase prefill attention
// (sink + local tail exact, cluster ranking, second-order cumulant far field, exact near clusters / pages).

#include <cstdint>

#include "ggml.h"

bool ggml_cuda_fattn_fmm2_applies(const ggml_tensor * dst, int device);
void ggml_cuda_flash_attn_ext_fmm2(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the implementation entry points (fmm2.cu); the public hooks in ggml-cuda.cu validate the CUDA buffers around them
void ggml_cuda_fmm2_reset_device(ggml_tensor * state, int64_t kv_size, int device, cudaStream_t stream, bool sync);
bool ggml_cuda_fmm2_ingest_ctx(ggml_backend_cuda_context & ctx, ggml_tensor * state, ggml_tensor * k, ggml_tensor * v,
        int64_t pos_begin, int64_t pos_end, int64_t * seeded_io, int64_t pos0, int64_t kv_size);

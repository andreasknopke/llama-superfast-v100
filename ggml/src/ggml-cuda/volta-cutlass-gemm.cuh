#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

// CUTLASS SM70 (V100) FP16-accumulate GEMM: C[m, n] = A[m, k] * B[k, n], A row-major, B column-major,
// C row-major, all FP16. Returns false when CUTLASS cannot implement the requested shape (caller falls back).
bool ggml_cuda_volta_cutlass_gemm_f16acc(const half * x_f16, const half * w_f16, half * out_f16,
        int m, int n, int k, cudaStream_t stream);

// CUTLASS SM70 FP16-accumulate interleaved gate+up -> SwiGLU GEMM. w_interleaved_f16 has 2*inter rows (gate row r at
// 2r, up row r at 2r+1), x_f16 is [T, k] row-major, out_f32 is [T, inter] row-major. Returns false if not implementable.
bool ggml_cuda_volta_cutlass_swiglu_f16acc_pair(const half * x_f16, const half * w_interleaved_f16,
        float * out_f32, int m, int inter, int k, cudaStream_t stream);

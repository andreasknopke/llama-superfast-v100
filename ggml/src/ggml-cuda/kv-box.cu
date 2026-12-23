#include "kv-box.cuh"

// The per-64-cell K bounding boxes of a Muse-Glimmer global (NoPE) KV layer, exact interval-box pruning's sidecar:
//   box_min[dim, page] = min over the keys written into cells 64*page..64*page+63 of dimension dim
//   box_max[dim, page] = max ...
// A new key row at cell c = idxs[i] is read back from the cache (F16 or Q8_0, the exact value the attention kernel
// sees) and folded into its page with float min/max atomics. The buffers are zero-initialised, and 0 is folded into
// every bound: [min(0, values), max(0, values)] still contains all of them, so an untouched page is a valid (loose) box.

static __device__ __forceinline__ void atomic_min_f32(float * addr, const float v) {
    uint32_t * a = reinterpret_cast<uint32_t *>(addr);
    uint32_t old = *a;
    while (true) {
        const float cur = __uint_as_float(old);
        if (cur <= v) {
            return;
        }
        const uint32_t assumed = old;
        old = atomicCAS(a, assumed, __float_as_uint(v));
        if (assumed == old) {
            return;
        }
    }
}

static __device__ __forceinline__ void atomic_max_f32(float * addr, const float v) {
    uint32_t * a = reinterpret_cast<uint32_t *>(addr);
    uint32_t old = *a;
    while (true) {
        const float cur = __uint_as_float(old);
        if (cur >= v) {
            return;
        }
        const uint32_t assumed = old;
        old = atomicCAS(a, assumed, __float_as_uint(v));
        if (assumed == old) {
            return;
        }
    }
}

static __global__ void kv_box_update_kernel(
        const char * __restrict__ k_cache, const int64_t k_nb1,
        const int64_t * __restrict__ idxs,
        float * __restrict__ box_min, float * __restrict__ box_max,
        const int n_embd, const int n_tok, const int is_q8) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (int64_t) n_tok*n_embd) {
        return;
    }
    const int tok  = (int) (i / n_embd);
    const int dim  = (int) (i % n_embd);
    const int64_t cell = __ldg(idxs + tok);
    if (cell < 0) {
        return;
    }
    const char * row = k_cache + cell*k_nb1;
    float v;
    if (!is_q8) {
        v = __half2float(__ldg(reinterpret_cast<const __half *>(row) + dim));
    } else {
        const char * blk = row + 34*(dim >> 5);
        const float d = __half2float(__ldg(reinterpret_cast<const __half *>(blk)));
        const int8_t q = (int8_t) __ldg(blk + 2 + (dim & 31));
        // the attention kernel rounds the dequantised value to F16 when it loads a Q8_0 key
        v = __half2float(__float2half_rn(d*q));
    }
    const int64_t page = cell >> 6;
    const int64_t b = page*n_embd + dim;
    atomic_min_f32(box_min + b, v);
    atomic_max_f32(box_max + b, v);
}

void ggml_cuda_op_kv_box_update(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * k_set = dst->src[0];
    const ggml_tensor * idxs  = dst->src[1];
    const ggml_tensor * bmin  = dst->src[2];
    const ggml_tensor * bmax  = dst->src[3];

    GGML_ASSERT(k_set->type == GGML_TYPE_F16 || k_set->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(idxs->type == GGML_TYPE_I64);

    const int n_embd = (int) k_set->ne[0];
    const int n_tok  = (int) idxs->ne[0];
    const int is_q8  = k_set->type == GGML_TYPE_Q8_0;
    const int64_t n  = (int64_t) n_embd*n_tok;
    if (n == 0) {
        return;
    }
    const int nblocks = (int) ((n + 255)/256);
    kv_box_update_kernel<<<nblocks, 256, 0, ctx.stream()>>>(
        (const char *) k_set->data, k_set->nb[1], (const int64_t *) idxs->data,
        (float *) bmin->data, (float *) bmax->data, n_embd, n_tok, is_q8);
    CUDA_CHECK(cudaGetLastError());
}

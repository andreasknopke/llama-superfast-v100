// Muse-Glimmer global (NoPE) layer FMM-2 for Volta (fmm2.cuh): cluster index ingest + multi-phase prefill attention
#include "common.cuh"
#include "fattn-common.cuh"
#include "fmm2.cuh"
#include "ggml-fmm2.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fmm2k {

__device__ __forceinline__ void load_v(half2 (&dst)[4], const half2 * __restrict__ base, int stride) {
    const int lane = int(threadIdx.x) & 31;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        dst[l] = base[(((l / 2) * 4) + (lane & 3)) * stride + (((lane / 16) * 2) + (l % 2))];
    }
}

__device__ __forceinline__ void mma_qk(float (&d)[8], const half2 (&q)[4], const half2 (&k)[4]) {
    const int * A = reinterpret_cast<const int *>(q);
    const int * B = reinterpret_cast<const int *>(k);
    int * C = reinterpret_cast<int *>(d);
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
                 "{%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+r"(C[0]), "+r"(C[1]), "+r"(C[2]), "+r"(C[3]), "+r"(C[4]), "+r"(C[5]), "+r"(C[6]), "+r"(C[7])
                 : "r"(A[0]), "r"(A[1]), "r"(B[0]), "r"(B[1]));
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
                 "{%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+r"(C[0]), "+r"(C[1]), "+r"(C[2]), "+r"(C[3]), "+r"(C[4]), "+r"(C[5]), "+r"(C[6]), "+r"(C[7])
                 : "r"(A[2]), "r"(A[3]), "r"(B[2]), "r"(B[3]));
}

__device__ __forceinline__ void mma_pv(half2 (&pv)[4], const half2 (&p)[4], const half2 (&v)[4]) {
    const int * A = reinterpret_cast<const int *>(p);
    const int * B = reinterpret_cast<const int *>(v);
    int * C = reinterpret_cast<int *>(pv);
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f16.f16.f16.f16 "
                 "{%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%0, %1, %2, %3};"
                 : "+r"(C[0]), "+r"(C[1]), "+r"(C[2]), "+r"(C[3])
                 : "r"(A[0]), "r"(A[1]), "r"(B[0]), "r"(B[1]));
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f16.f16.f16.f16 "
                 "{%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%0, %1, %2, %3};"
                 : "+r"(C[0]), "+r"(C[1]), "+r"(C[2]), "+r"(C[3])
                 : "r"(A[2]), "r"(A[3]), "r"(B[2]), "r"(B[3]));
}

__device__ __forceinline__ void softmax_to_half2(half2 (&p)[4], const float (&d)[8]) {
    // register-only form of the Volta P fragment conversion (no dynamically indexed array, keeps p in registers)
    const bool hi = ((int(threadIdx.x) & 3) >> 1) != 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 4) {
        const half2 a  = __floats2half2_rn(d[l0 + 0], d[l0 + 1]);
        const half2 b  = __floats2half2_rn(d[l0 + 2], d[l0 + 3]);
        const half2 a2 = __shfl_xor_sync(0xFFFFFFFFu, a, 2, 32);
        const half2 b2 = __shfl_xor_sync(0xFFFFFFFFu, b, 2, 32);
        p[l0 / 2 + 0] = hi ? b2 : a;
        p[l0 / 2 + 1] = hi ? b  : a2;
    }
}

// reads the 4 halves (dims 4*lane .. 4*lane+3) of one 128-wide KV row into the lane's 2 half2
template <bool KVQ8>
__device__ __forceinline__ void load_kv_row4(half2 (&out)[2], const char * __restrict__ base, const int lane) {
    if constexpr (!KVQ8) {
        const uint2 v = __ldg(reinterpret_cast<const uint2 *>(base) + lane);
        const half2 * h = reinterpret_cast<const half2 *>(&v);
        out[0] = h[0];
        out[1] = h[1];
    } else {
        const int blk = lane >> 3;
        const char * bp = base + 34 * blk;
        const half d = __ushort_as_half(__ldg(reinterpret_cast<const unsigned short *>(bp)));
        const unsigned char * qs = reinterpret_cast<const unsigned char *>(bp + 2 + 4 * (lane & 7));
        const float df = __half2float(d);
        const int b0 = (int) (int8_t) __ldg(qs + 0);
        const int b1 = (int) (int8_t) __ldg(qs + 1);
        const int b2 = (int) (int8_t) __ldg(qs + 2);
        const int b3 = (int) (int8_t) __ldg(qs + 3);
        out[0] = __floats2half2_rn(b0 * df, b1 * df);
        out[1] = __floats2half2_rn(b2 * df, b3 * df);
    }
}

constexpr int D      = fmm2::kHeadDim;
constexpr int G      = 16;
constexpr int QH     = 32;
constexpr int KVH    = fmm2::kKvHeads;
constexpr int M      = fmm2::kClusters;
constexpr int PS     = fmm2::kPage;
constexpr int SINK   = fmm2::kSink;
constexpr int STRIDE = 68;
constexpr float LOG2E = 1.4426950408889634f;

struct head_view {
    half *    cent;
    half *    mu;
    half *    vmean;
    float *   sum_k;
    float *   sum_k2;
    float *   sum_v;
    int32_t * count;
    float *   log_count;
    float *   trace;
    int32_t * head_page;
    int32_t * page_next;
    int32_t * page_len;
    int32_t * page_toks;
    half *    page_mu;
    half *    page_vmean;
    float *   page_log_len;
    int32_t * num_pages;
};

__device__ __forceinline__ head_view get_head_view(char * base, const fmm2::layout_t & L, int h) {
    const size_t o = size_t(h) * L.head_stride;
    head_view hv;
    hv.cent        = reinterpret_cast<half *>   (base + o + L.cent);
    hv.mu          = reinterpret_cast<half *>   (base + o + L.mu);
    hv.vmean       = reinterpret_cast<half *>   (base + o + L.vmean);
    hv.sum_k       = reinterpret_cast<float *>  (base + o + L.sum_k);
    hv.sum_k2      = reinterpret_cast<float *>  (base + o + L.sum_k2);
    hv.sum_v       = reinterpret_cast<float *>  (base + o + L.sum_v);
    hv.count       = reinterpret_cast<int32_t *>(base + o + L.count);
    hv.log_count   = reinterpret_cast<float *>  (base + o + L.log_count);
    hv.trace       = reinterpret_cast<float *>  (base + o + L.trace);
    hv.head_page   = reinterpret_cast<int32_t *>(base + o + L.head_page);
    hv.page_next   = reinterpret_cast<int32_t *>(base + o + L.page_next);
    hv.page_len    = reinterpret_cast<int32_t *>(base + o + L.page_len);
    hv.page_toks   = reinterpret_cast<int32_t *>(base + o + L.page_toks);
    hv.page_mu     = reinterpret_cast<half *>   (base + o + L.page_mu);
    hv.page_vmean  = reinterpret_cast<half *>   (base + o + L.page_vmean);
    hv.page_log_len = reinterpret_cast<float *> (base + o + L.page_log_len);
    hv.num_pages   = reinterpret_cast<int32_t *>(base) + (h == 0 ? fmm2::kCtrlNumPages0 : fmm2::kCtrlNumPages1);
    return hv;
}

__device__ __forceinline__ float fast_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void atomicMaxFloat(float * addr, float val) {
    int * addr_i = reinterpret_cast<int *>(addr);
    int old = *addr_i;
    while (__int_as_float(old) < val) {
        const int assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old == assumed) { break; }
    }
}

template <bool KVQ8>
__device__ __forceinline__ void load_kv4(
        const char * __restrict__ kbase, int64_t nbk1, int64_t nbk2,
        const char * __restrict__ vbase, int64_t nbv1, int64_t nbv2,
        int pos, int kv_head, int lane,
        float & k0, float & k1, float & k2, float & k3,
        float & v0, float & v1, float & v2, float & v3) {
    half2 hk[2], hv[2];
    load_kv_row4<KVQ8>(hk, kbase + int64_t(pos) * nbk1 + int64_t(kv_head) * nbk2, lane);
    load_kv_row4<KVQ8>(hv, vbase + int64_t(pos) * nbv1 + int64_t(kv_head) * nbv2, lane);
    const float2 ka = __half22float2(hk[0]);
    const float2 kb = __half22float2(hk[1]);
    k0 = ka.x; k1 = ka.y; k2 = kb.x; k3 = kb.y;
    const float2 va = __half22float2(hv[0]);
    const float2 vb = __half22float2(hv[1]);
    v0 = va.x; v1 = va.y; v2 = vb.x; v3 = vb.y;
}

// ---------------------------------------------------------------------------
// index management and online spherical k-means ingest
// ---------------------------------------------------------------------------

__global__ void fmm2_reset_kernel(char * __restrict__ base, int64_t kv_size) {
    const fmm2::layout_t L = fmm2::make_layout_kv(kv_size);
    const int tid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int nth = int(gridDim.x) * int(blockDim.x);
    if (tid == 0) {
        int32_t * ctrl = reinterpret_cast<int32_t *>(base);
        ctrl[fmm2::kCtrlNumPages0]  = 0;
        ctrl[fmm2::kCtrlNumPages1]  = 0;
        ctrl[fmm2::kCtrlMaxPages]   = int32_t(L.max_pages);
        ctrl[fmm2::kCtrlIndexedEnd] = SINK;
        ctrl[fmm2::kCtrlPos0]       = 0;
        ctrl[fmm2::kCtrlSeeded]     = 0;
    }
    for (int h = 0; h < KVH; ++h) {
        const head_view hs = get_head_view(base, L, h);
        for (int i = tid; i < M; i += nth) {
            hs.count[i]     = 0;
            hs.log_count[i] = -1.0e30f;
            hs.trace[i]     = 0.0f;
            hs.head_page[i] = -1;
        }
        const int elems = M * D;
        for (int i = tid; i < elems; i += nth) {
            hs.sum_k[i]  = 0.0f;
            hs.sum_k2[i] = 0.0f;
            hs.sum_v[i]  = 0.0f;
            hs.mu[i]     = __float2half(0.0f);
            hs.vmean[i]  = __float2half(0.0f);
        }
    }
}

template <bool KVQ8>
__global__ void fmm2_dequant_k_range_kernel(int pos_begin, int count, int kv_head,
        const char * __restrict__ kbase, int64_t nbk1, int64_t nbk2, half * __restrict__ k_out) {
    const int rel  = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    if (rel >= count) { return; }
    const int pos = pos_begin + rel;
    const char * rowp = kbase + int64_t(pos) * nbk1 + int64_t(kv_head) * nbk2;
    half2 * dst = reinterpret_cast<half2 *>(k_out + int64_t(rel) * D);
    half2 h[2];
    load_kv_row4<KVQ8>(h, rowp, lane);
    dst[lane * 2]     = h[0];
    dst[lane * 2 + 1] = h[1];
}

__global__ void fmm2_seed_centroids_kernel(const half * __restrict__ k_dense, int count, half * __restrict__ cent_f16) {
    const int c    = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    if (c >= M) { return; }
    const int src = int((int64_t(c) * count) / M);
    const uint2 v = __ldg(reinterpret_cast<const uint2 *>(k_dense + int64_t(src) * D) + lane);
    const half2 * h2 = reinterpret_cast<const half2 *>(&v);
    const float2 a = __half22float2(h2[0]);
    const float2 b = __half22float2(h2[1]);
    float sq = a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, off); }
    const float inv = (sq > 1e-12f) ? (sqrtf(float(D)) * rsqrtf(sq)) : 1.0f;
    uint2 out;
    half2 * oh = reinterpret_cast<half2 *>(&out);
    oh[0] = __floats2half2_rn(a.x * inv, a.y * inv);
    oh[1] = __floats2half2_rn(b.x * inv, b.y * inv);
    reinterpret_cast<uint2 *>(cent_f16 + int64_t(c) * D)[lane] = out;
}

__global__ void fmm2_argmax512_hist_kernel(const half * __restrict__ dots, int count,
        int32_t * __restrict__ assign_out, int32_t * __restrict__ hist_out) {
    const int t    = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    if (t >= count) { return; }
    const half * row = dots + int64_t(t) * M;
    float best_v = -1.0e30f;
    int   best_c = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int c = lane + i * 32;
        const float v = __half2float(row[c]);
        if (v > best_v) { best_v = v; best_c = c; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int   oc = __shfl_xor_sync(0xffffffffu, best_c, off);
        if (ov > best_v || (ov == best_v && oc < best_c)) { best_v = ov; best_c = oc; }
    }
    if (lane == 0) {
        assign_out[t] = best_c;
        atomicAdd(&hist_out[best_c], 1);
    }
}

__global__ void fmm2_prefix_sum512_kernel(const int32_t * __restrict__ hist, int32_t * __restrict__ offsets,
        int32_t * __restrict__ cursors) {
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int c = 0; c < M; ++c) {
            offsets[c] = acc;
            cursors[c] = acc;
            acc += hist[c];
        }
        offsets[M] = acc;
    }
}

__global__ void fmm2_scatter_buckets_kernel(const int32_t * __restrict__ assign, int pos_begin, int count,
        int32_t * __restrict__ cursors, int32_t * __restrict__ bucket_pos) {
    const int t = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (t >= count) { return; }
    const int c   = assign[t];
    const int dst = atomicAdd(&cursors[c], 1);
    bucket_pos[dst] = pos_begin + t;
}

__global__ void fmm2_lloyd_update_centroids_kernel(const half * __restrict__ k_dense, int pos_begin,
        const int32_t * __restrict__ offsets, const int32_t * __restrict__ bucket_pos, half * __restrict__ cent_f16) {
    const int c    = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    if (c >= M) { return; }
    const int b0 = offsets[c];
    const int b1 = offsets[c + 1];
    if (b0 >= b1) { return; }
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = b0; i < b1; ++i) {
        const int rel = bucket_pos[i] - pos_begin;
        const uint2 v = __ldg(reinterpret_cast<const uint2 *>(k_dense + int64_t(rel) * D) + lane);
        const half2 * h2 = reinterpret_cast<const half2 *>(&v);
        const float2 a = __half22float2(h2[0]);
        const float2 b = __half22float2(h2[1]);
        s0 += a.x; s1 += a.y; s2 += b.x; s3 += b.y;
    }
    float sq = s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, off); }
    const float inv = (sq > 1e-12f) ? (sqrtf(float(D)) * rsqrtf(sq)) : 1.0f;
    uint2 out;
    half2 * oh = reinterpret_cast<half2 *>(&out);
    oh[0] = __floats2half2_rn(s0 * inv, s1 * inv);
    oh[1] = __floats2half2_rn(s2 * inv, s3 * inv);
    reinterpret_cast<uint2 *>(cent_f16 + int64_t(c) * D)[lane] = out;
}

template <bool KVQ8>
__global__ void fmm2_commit_clusters_kernel(
        char * __restrict__ base, const fmm2::layout_t L, int kv_head,
        const char * __restrict__ kbase, int64_t nbk1, int64_t nbk2,
        const char * __restrict__ vbase, int64_t nbv1, int64_t nbv2,
        const int32_t * __restrict__ offsets, const int32_t * __restrict__ bucket_pos) {
    const int c    = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    if (c >= M) { return; }
    const int b0 = offsets[c];
    const int b1 = offsets[c + 1];
    const int add_n = b1 - b0;
    if (add_n <= 0) { return; }

    const head_view hs = get_head_view(base, L, kv_head);
    const int max_pages = int(L.max_pages);

    __shared__ int s_first_touched;
    __shared__ int s_stop_page;
    if (lane == 0) {
        const int prev_head = hs.head_page[c];
        s_stop_page = (prev_head >= 0) ? hs.page_next[prev_head] : -1;
        int cur_page = prev_head;
        int cur_len  = (cur_page >= 0) ? hs.page_len[cur_page] : PS;
        for (int i = b0; i < b1; ++i) {
            if (cur_page < 0 || cur_len >= PS) {
                const int np = atomicAdd(hs.num_pages, 1);
                if (np < max_pages) {
                    hs.page_next[np] = cur_page;
                    hs.page_len[np]  = 0;
                    hs.head_page[c]  = np;
                    cur_page         = np;
                    cur_len          = 0;
                } else {
                    break;
                }
            }
            hs.page_toks[int64_t(cur_page) * PS + cur_len] = bucket_pos[i];
            cur_len++;
            hs.page_len[cur_page] = cur_len;
        }
        s_first_touched = hs.head_page[c];
    }
    __syncwarp();

    for (int pg = s_first_touched; pg >= 0 && pg != s_stop_page; pg = hs.page_next[pg]) {
        const int plen = hs.page_len[pg];
        const int32_t * ptoks = hs.page_toks + int64_t(pg) * PS;
        float pk0 = 0.f, pk1 = 0.f, pk2 = 0.f, pk3 = 0.f;
        float pv0 = 0.f, pv1 = 0.f, pv2 = 0.f, pv3 = 0.f;
        for (int j = 0; j < plen; ++j) {
            float k0, k1, k2, k3, v0, v1, v2, v3;
            load_kv4<KVQ8>(kbase, nbk1, nbk2, vbase, nbv1, nbv2, ptoks[j], kv_head, lane, k0, k1, k2, k3, v0, v1, v2, v3);
            pk0 += k0; pk1 += k1; pk2 += k2; pk3 += k3;
            pv0 += v0; pv1 += v1; pv2 += v2; pv3 += v3;
        }
        const float pinv = 1.0f / float(max(1, plen));
        uint2 pmu, pvm;
        reinterpret_cast<half2 *>(&pmu)[0] = __floats2half2_rn(pk0 * pinv, pk1 * pinv);
        reinterpret_cast<half2 *>(&pmu)[1] = __floats2half2_rn(pk2 * pinv, pk3 * pinv);
        reinterpret_cast<half2 *>(&pvm)[0] = __floats2half2_rn(pv0 * pinv, pv1 * pinv);
        reinterpret_cast<half2 *>(&pvm)[1] = __floats2half2_rn(pv2 * pinv, pv3 * pinv);
        const int64_t p_u2 = int64_t(pg) * (D / 4) + lane;
        reinterpret_cast<uint2 *>(hs.page_mu)[p_u2]    = pmu;
        reinterpret_cast<uint2 *>(hs.page_vmean)[p_u2] = pvm;
        if (lane == 0) { hs.page_log_len[pg] = logf(float(max(1, plen))); }
    }

    const int64_t b = int64_t(c) * D + lane * 4;
    float sk0 = hs.sum_k[b + 0], sk1 = hs.sum_k[b + 1], sk2 = hs.sum_k[b + 2], sk3 = hs.sum_k[b + 3];
    float sq0 = hs.sum_k2[b + 0], sq1 = hs.sum_k2[b + 1], sq2 = hs.sum_k2[b + 2], sq3 = hs.sum_k2[b + 3];
    float sv0 = hs.sum_v[b + 0], sv1 = hs.sum_v[b + 1], sv2 = hs.sum_v[b + 2], sv3 = hs.sum_v[b + 3];
    for (int i = b0; i < b1; ++i) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        load_kv4<KVQ8>(kbase, nbk1, nbk2, vbase, nbv1, nbv2, bucket_pos[i], kv_head, lane, k0, k1, k2, k3, v0, v1, v2, v3);
        sk0 += k0; sk1 += k1; sk2 += k2; sk3 += k3;
        sq0 += k0 * k0; sq1 += k1 * k1; sq2 += k2 * k2; sq3 += k3 * k3;
        sv0 += v0; sv1 += v1; sv2 += v2; sv3 += v3;
    }
    hs.sum_k[b + 0] = sk0; hs.sum_k[b + 1] = sk1; hs.sum_k[b + 2] = sk2; hs.sum_k[b + 3] = sk3;
    hs.sum_k2[b + 0] = sq0; hs.sum_k2[b + 1] = sq1; hs.sum_k2[b + 2] = sq2; hs.sum_k2[b + 3] = sq3;
    hs.sum_v[b + 0] = sv0; hs.sum_v[b + 1] = sv1; hs.sum_v[b + 2] = sv2; hs.sum_v[b + 3] = sv3;

    const int new_cnt = hs.count[c] + add_n;
    if (lane == 0) {
        hs.count[c]     = new_cnt;
        hs.log_count[c] = logf(float(new_cnt));
    }
    const float inv = 1.0f / float(new_cnt);
    const float m0 = sk0 * inv, m1 = sk1 * inv, m2 = sk2 * inv, m3 = sk3 * inv;
    const float vr0 = fminf(4.0f, fmaxf(0.0f, sq0 * inv - m0 * m0));
    const float vr1 = fminf(4.0f, fmaxf(0.0f, sq1 * inv - m1 * m1));
    const float vr2 = fminf(4.0f, fmaxf(0.0f, sq2 * inv - m2 * m2));
    const float vr3 = fminf(4.0f, fmaxf(0.0f, sq3 * inv - m3 * m3));
    float vr_sum = vr0 + vr1 + vr2 + vr3;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { vr_sum += __shfl_xor_sync(0xffffffffu, vr_sum, off); }
    if (lane == 0) {
        hs.trace[c] = fminf(5.77f, vr_sum * (0.5f / 128.0f * LOG2E));
    }
    uint2 mu_p, vm_p;
    reinterpret_cast<half2 *>(&mu_p)[0] = __floats2half2_rn(m0, m1);
    reinterpret_cast<half2 *>(&mu_p)[1] = __floats2half2_rn(m2, m3);
    reinterpret_cast<half2 *>(&vm_p)[0] = __floats2half2_rn(sv0 * inv, sv1 * inv);
    reinterpret_cast<half2 *>(&vm_p)[1] = __floats2half2_rn(sv2 * inv, sv3 * inv);
    const int64_t c_u2 = int64_t(c) * (D / 4) + lane;
    reinterpret_cast<uint2 *>(hs.mu)[c_u2]    = mu_p;
    reinterpret_cast<uint2 *>(hs.vmean)[c_u2] = vm_p;
}

// ---------------------------------------------------------------------------
// fused Volta HMMA FMM-2 prefill attention
// ---------------------------------------------------------------------------

__device__ __forceinline__ void load_qp_u4(half2 (&dst)[4], const half2 * __restrict__ base, int stride) {
    const int row = int(threadIdx.x) & 31;
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(base + row * stride);
}

__device__ __forceinline__ void load_k_u4(half2 (&dst)[4], const half2 * __restrict__ base, int stride) {
    const int lane = int(threadIdx.x) & 31;
    const int row  = ((lane >> 4) * 4) + (lane & 3);
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(base + row * stride);
}

__device__ __forceinline__ void load_32_rows_f16_direct(half2 (*kv_smem)[STRIDE], const half * __restrict__ src_mat, int row_base) {
    const int tid = int(threadIdx.x);
    const int c8  = tid & 15;
    const int r0  = tid >> 4;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = r0 + p * 16;
        const uint4 * src = reinterpret_cast<const uint4 *>(src_mat + int64_t(row_base + r) * D);
        *reinterpret_cast<uint4 *>(&kv_smem[r][c8 * 4]) = __ldg(src + c8);
    }
}

__device__ __forceinline__ void compute_32_mu_scores(
        const half2 * __restrict__ my_q, half2 (*kv_smem)[STRIDE], const half * __restrict__ mu_f16, int c_base,
        float scale_l2, float (&d0)[8], float (&d1)[8], float (&d2)[8], float (&d3)[8]) {
    load_32_rows_f16_direct(kv_smem, mu_f16, c_base);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) { d0[i] = 0.f; d1[i] = 0.f; d2[i] = 0.f; d3[i] = 0.f; }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 qf[4], kf[4];
        load_qp_u4(qf, my_q + dt * 4, STRIDE);
        load_k_u4(kf, &kv_smem[0][dt * 4], STRIDE);  mma_qk(d0, qf, kf);
        load_k_u4(kf, &kv_smem[8][dt * 4], STRIDE);  mma_qk(d1, qf, kf);
        load_k_u4(kf, &kv_smem[16][dt * 4], STRIDE); mma_qk(d2, qf, kf);
        load_k_u4(kf, &kv_smem[24][dt * 4], STRIDE); mma_qk(d3, qf, kf);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d0[i] *= scale_l2; d1[i] *= scale_l2; d2[i] *= scale_l2; d3[i] *= scale_l2;
    }
}

__device__ __forceinline__ void load_32_pages_f16_indirect(
        half2 (*kv_smem)[STRIDE], const half * __restrict__ src_mat, const uint16_t * __restrict__ pg_ids, int pb, int pvalid) {
    const int tid = int(threadIdx.x);
    const int c8  = tid & 15;
    const int r0  = tid >> 4;
    const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = r0 + p * 16;
        uint4 v = zv;
        if (r < pvalid) {
            const int pid = int(pg_ids[pb + r]);
            v = __ldg(reinterpret_cast<const uint4 *>(src_mat + int64_t(pid) * D) + c8);
        }
        *reinterpret_cast<uint4 *>(&kv_smem[r][c8 * 4]) = v;
    }
}

__device__ __forceinline__ void compute_32_page_mu_scores(
        const half2 * __restrict__ my_q, half2 (*kv_smem)[STRIDE], const half * __restrict__ page_mu_f16,
        const uint16_t * __restrict__ pg_ids, int pb, int pvalid, float scale_l2,
        float (&d0)[8], float (&d1)[8], float (&d2)[8], float (&d3)[8]) {
    load_32_pages_f16_indirect(kv_smem, page_mu_f16, pg_ids, pb, pvalid);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) { d0[i] = 0.f; d1[i] = 0.f; d2[i] = 0.f; d3[i] = 0.f; }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 qf[4], kf[4];
        load_qp_u4(qf, my_q + dt * 4, STRIDE);
        load_k_u4(kf, &kv_smem[0][dt * 4], STRIDE);  mma_qk(d0, qf, kf);
        load_k_u4(kf, &kv_smem[8][dt * 4], STRIDE);  mma_qk(d1, qf, kf);
        load_k_u4(kf, &kv_smem[16][dt * 4], STRIDE); mma_qk(d2, qf, kf);
        load_k_u4(kf, &kv_smem[24][dt * 4], STRIDE); mma_qk(d3, qf, kf);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d0[i] *= scale_l2; d1[i] *= scale_l2; d2[i] *= scale_l2; d3[i] *= scale_l2;
    }
}

__device__ __forceinline__ void fmm_softmax_update_32(
        float (&d0)[8], float (&d1)[8], float (&d2)[8], float (&d3)[8], int lane, bool is_hi,
        float & my_m, float & my_l, half2 (&o_reg)[16][4],
        half2 (&pf0)[4], half2 (&pf1)[4], half2 (&pf2)[4], half2 (&pf3)[4]) {
    const int idx_lo[4] = {0, 1, 4, 5};
    const int idx_hi[4] = {2, 3, 6, 7};
    float m_lo = -1.0e30f, m_hi = -1.0e30f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int il = idx_lo[c], ih = idx_hi[c];
        m_lo = fmaxf(m_lo, fmaxf(fmaxf(d0[il], d1[il]), fmaxf(d2[il], d3[il])));
        m_hi = fmaxf(m_hi, fmaxf(fmaxf(d0[ih], d1[ih]), fmaxf(d2[ih], d3[ih])));
    }
    m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
    m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
    const float old_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
    const float old_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
    const float new_m_lo = fmaxf(old_m_lo, m_lo);
    const float new_m_hi = fmaxf(old_m_hi, m_hi);

    float sum_lo = 0.0f, sum_hi = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int il = idx_lo[c], ih = idx_hi[c];
        d0[il] = (d0[il] > -1.0e29f) ? fast_ex2(d0[il] - new_m_lo) : 0.0f;
        d0[ih] = (d0[ih] > -1.0e29f) ? fast_ex2(d0[ih] - new_m_hi) : 0.0f;
        d1[il] = (d1[il] > -1.0e29f) ? fast_ex2(d1[il] - new_m_lo) : 0.0f;
        d1[ih] = (d1[ih] > -1.0e29f) ? fast_ex2(d1[ih] - new_m_hi) : 0.0f;
        d2[il] = (d2[il] > -1.0e29f) ? fast_ex2(d2[il] - new_m_lo) : 0.0f;
        d2[ih] = (d2[ih] > -1.0e29f) ? fast_ex2(d2[ih] - new_m_hi) : 0.0f;
        d3[il] = (d3[il] > -1.0e29f) ? fast_ex2(d3[il] - new_m_lo) : 0.0f;
        d3[ih] = (d3[ih] > -1.0e29f) ? fast_ex2(d3[ih] - new_m_hi) : 0.0f;
        sum_lo += d0[il] + d1[il] + d2[il] + d3[il];
        sum_hi += d0[ih] + d1[ih] + d2[ih] + d3[ih];
    }
    sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
    sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);

    const float new_m = is_hi ? new_m_hi : new_m_lo;
    const float rsum  = is_hi ? sum_hi : sum_lo;
    const float alpha = (my_m > -1.0e29f && new_m > -1.0e29f) ? fast_ex2(my_m - new_m) : 0.0f;
    const half2 ah2   = __float2half2_rn(alpha);
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_reg[dt][0] = __hmul2(o_reg[dt][0], ah2);
        o_reg[dt][1] = __hmul2(o_reg[dt][1], ah2);
        o_reg[dt][2] = __hmul2(o_reg[dt][2], ah2);
        o_reg[dt][3] = __hmul2(o_reg[dt][3], ah2);
    }
    my_l = my_l * alpha + rsum;
    my_m = new_m;

    softmax_to_half2(pf0, d0);
    softmax_to_half2(pf1, d1);
    softmax_to_half2(pf2, d2);
    softmax_to_half2(pf3, d3);
}

__device__ __forceinline__ void load_planar_32_f16(
        half2 (*kv_smem)[STRIDE], const half * __restrict__ planar_kv, int kv_head, int planar_stride, int row_base, int valid) {
    const int tid = int(threadIdx.x);
    const int c8  = tid & 15;
    const int r0  = tid >> 4;
    const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = r0 + p * 16;
        uint4 v = zv;
        if (r < valid) {
            const int64_t ridx = int64_t(kv_head) * planar_stride + row_base + r;
            v = __ldg(reinterpret_cast<const uint4 *>(planar_kv + ridx * D) + c8);
        }
        *reinterpret_cast<uint4 *>(&kv_smem[r][c8 * 4]) = v;
    }
}

__device__ __forceinline__ void attend_planar_tile32(
        const half2 * __restrict__ my_q, half2 (*kv_smem)[STRIDE],
        const half * __restrict__ k_planar, const half * __restrict__ v_planar, int kv_head, int planar_stride,
        int row_base, int base_pos, int tile_valid, bool check_causal, int my_max_kv, int lane, bool is_hi,
        float scale_l2, float & my_m, float & my_l, half2 (&o_reg)[16][4]) {
    const int col_base  = lane & 2;
    const int cols[4]   = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4] = {0, 1, 4, 5};
    const int idx_hi[4] = {2, 3, 6, 7};

    load_planar_32_f16(kv_smem, k_planar, kv_head, planar_stride, row_base, tile_valid);
    __syncthreads();

    float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 qf[4], kf[4];
        load_qp_u4(qf, my_q + dt * 4, STRIDE);
        load_k_u4(kf, &kv_smem[0][dt * 4], STRIDE);  mma_qk(d0, qf, kf);
        load_k_u4(kf, &kv_smem[8][dt * 4], STRIDE);  mma_qk(d1, qf, kf);
        load_k_u4(kf, &kv_smem[16][dt * 4], STRIDE); mma_qk(d2, qf, kf);
        load_k_u4(kf, &kv_smem[24][dt * 4], STRIDE); mma_qk(d3, qf, kf);
    }

    if (!check_causal && tile_valid == 32) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            d0[i] *= scale_l2; d1[i] *= scale_l2; d2[i] *= scale_l2; d3[i] *= scale_l2;
        }
    } else {
        const int v0 = min(8, tile_valid);
        const int v1 = min(8, max(0, tile_valid - 8));
        const int v2 = min(8, max(0, tile_valid - 16));
        const int v3 = min(8, max(0, tile_valid - 24));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = idx_lo[c], ih = idx_hi[c];
            const bool ok0 = (cols[c] < v0) && (!check_causal || (base_pos + cols[c] <= my_max_kv));
            const bool ok1 = (cols[c] < v1) && (!check_causal || (base_pos + 8 + cols[c] <= my_max_kv));
            const bool ok2 = (cols[c] < v2) && (!check_causal || (base_pos + 16 + cols[c] <= my_max_kv));
            const bool ok3 = (cols[c] < v3) && (!check_causal || (base_pos + 24 + cols[c] <= my_max_kv));
            d0[il] = ok0 ? (d0[il] * scale_l2) : -1.0e30f; d0[ih] = ok0 ? (d0[ih] * scale_l2) : -1.0e30f;
            d1[il] = ok1 ? (d1[il] * scale_l2) : -1.0e30f; d1[ih] = ok1 ? (d1[ih] * scale_l2) : -1.0e30f;
            d2[il] = ok2 ? (d2[il] * scale_l2) : -1.0e30f; d2[ih] = ok2 ? (d2[ih] * scale_l2) : -1.0e30f;
            d3[il] = ok3 ? (d3[il] * scale_l2) : -1.0e30f; d3[ih] = ok3 ? (d3[ih] * scale_l2) : -1.0e30f;
        }
    }

    half2 pf0[4], pf1[4], pf2[4], pf3[4];
    fmm_softmax_update_32(d0, d1, d2, d3, lane, is_hi, my_m, my_l, o_reg, pf0, pf1, pf2, pf3);
    __syncthreads();

    load_planar_32_f16(kv_smem, v_planar, kv_head, planar_stride, row_base, tile_valid);
    __syncthreads();

#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 vf[4];
        load_v(vf, &kv_smem[0][dt * 4], STRIDE);  mma_pv(o_reg[dt], pf0, vf);
        load_v(vf, &kv_smem[8][dt * 4], STRIDE);  mma_pv(o_reg[dt], pf1, vf);
        load_v(vf, &kv_smem[16][dt * 4], STRIDE); mma_pv(o_reg[dt], pf2, vf);
        load_v(vf, &kv_smem[24][dt * 4], STRIDE); mma_pv(o_reg[dt], pf3, vf);
    }
    __syncthreads();
}

template <bool KVQ8>
__device__ __forceinline__ void attend_exact_tile32(
        const half2 * __restrict__ my_q, half2 (*kv_smem)[STRIDE], const int (&pos_arr)[4], int tile_valid,
        bool check_causal, int my_max_kv, int kv_head, int warp, int lane, bool is_hi, float scale_l2,
        const char * __restrict__ kbase, int64_t nbk1, int64_t nbk2,
        const char * __restrict__ vbase, int64_t nbv1, int64_t nbv2,
        float & my_m, float & my_l, half2 (&o_reg)[16][4]) {
    const half2 z = __float2half2_rn(0.0f);
    const int col_base  = lane & 2;
    const int cols[4]   = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4] = {0, 1, 4, 5};
    const int idx_hi[4] = {2, 3, 6, 7};

#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = warp + p * 8;
        if (r < tile_valid) {
            half2 h[2];
            load_kv_row4<KVQ8>(h, kbase + int64_t(pos_arr[p]) * nbk1 + int64_t(kv_head) * nbk2, lane);
            kv_smem[r][lane * 2]     = h[0];
            kv_smem[r][lane * 2 + 1] = h[1];
        } else {
            kv_smem[r][lane * 2]     = z;
            kv_smem[r][lane * 2 + 1] = z;
        }
    }
    __syncthreads();

    float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 qf[4], kf[4];
        load_qp_u4(qf, my_q + dt * 4, STRIDE);
        load_k_u4(kf, &kv_smem[0][dt * 4], STRIDE);  mma_qk(d0, qf, kf);
        load_k_u4(kf, &kv_smem[8][dt * 4], STRIDE);  mma_qk(d1, qf, kf);
        load_k_u4(kf, &kv_smem[16][dt * 4], STRIDE); mma_qk(d2, qf, kf);
        load_k_u4(kf, &kv_smem[24][dt * 4], STRIDE); mma_qk(d3, qf, kf);
    }

    const int v0 = min(8, tile_valid);
    const int v1 = min(8, max(0, tile_valid - 8));
    const int v2 = min(8, max(0, tile_valid - 16));
    const int v3 = min(8, max(0, tile_valid - 24));
    if (!check_causal && tile_valid == 32) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            d0[i] *= scale_l2; d1[i] *= scale_l2; d2[i] *= scale_l2; d3[i] *= scale_l2;
        }
    } else {
        const int base_pos = pos_arr[0] - warp;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = idx_lo[c], ih = idx_hi[c];
            const bool ok0 = (cols[c] < v0) && (!check_causal || (base_pos + cols[c] <= my_max_kv));
            const bool ok1 = (cols[c] < v1) && (!check_causal || (base_pos + 8 + cols[c] <= my_max_kv));
            const bool ok2 = (cols[c] < v2) && (!check_causal || (base_pos + 16 + cols[c] <= my_max_kv));
            const bool ok3 = (cols[c] < v3) && (!check_causal || (base_pos + 24 + cols[c] <= my_max_kv));
            d0[il] = ok0 ? (d0[il] * scale_l2) : -1.0e30f; d0[ih] = ok0 ? (d0[ih] * scale_l2) : -1.0e30f;
            d1[il] = ok1 ? (d1[il] * scale_l2) : -1.0e30f; d1[ih] = ok1 ? (d1[ih] * scale_l2) : -1.0e30f;
            d2[il] = ok2 ? (d2[il] * scale_l2) : -1.0e30f; d2[ih] = ok2 ? (d2[ih] * scale_l2) : -1.0e30f;
            d3[il] = ok3 ? (d3[il] * scale_l2) : -1.0e30f; d3[ih] = ok3 ? (d3[ih] * scale_l2) : -1.0e30f;
        }
    }

    half2 pf0[4], pf1[4], pf2[4], pf3[4];
    fmm_softmax_update_32(d0, d1, d2, d3, lane, is_hi, my_m, my_l, o_reg, pf0, pf1, pf2, pf3);
    __syncthreads();

#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = warp + p * 8;
        if (r < tile_valid) {
            half2 h[2];
            load_kv_row4<KVQ8>(h, vbase + int64_t(pos_arr[p]) * nbv1 + int64_t(kv_head) * nbv2, lane);
            kv_smem[r][lane * 2]     = h[0];
            kv_smem[r][lane * 2 + 1] = h[1];
        } else {
            kv_smem[r][lane * 2]     = z;
            kv_smem[r][lane * 2 + 1] = z;
        }
    }
    __syncthreads();

#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 vf[4];
        load_v(vf, &kv_smem[0][dt * 4], STRIDE);  mma_pv(o_reg[dt], pf0, vf);
        load_v(vf, &kv_smem[8][dt * 4], STRIDE);  mma_pv(o_reg[dt], pf1, vf);
        load_v(vf, &kv_smem[16][dt * 4], STRIDE); mma_pv(o_reg[dt], pf2, vf);
        load_v(vf, &kv_smem[24][dt * 4], STRIDE); mma_pv(o_reg[dt], pf3, vf);
    }
    __syncthreads();
}

constexpr size_t kSmemBytes =
        (256 + 32) * STRIDE * sizeof(half2) +
        M * sizeof(float) +
        M * sizeof(uint16_t) +
        (M / 32) * sizeof(uint32_t) +
        64 * sizeof(int32_t) + 64;

template <bool KVQ8>
__global__ void fmm2_dequant_local_kv_planar_kernel(
        const char * __restrict__ state, int n_tok, int n_kv,
        const char * __restrict__ kbase, int64_t nbk1, int64_t nbk2,
        const char * __restrict__ vbase, int64_t nbv1, int64_t nbv2,
        int planar_stride, half * __restrict__ k_planar, half * __restrict__ v_planar) {
    const int idx  = int(blockIdx.x);
    const int kvh  = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int32_t * ctrl = reinterpret_cast<const int32_t *>(state);
    const int indexed_end = max(SINK, ctrl[fmm2::kCtrlIndexedEnd]);
    const int pos0 = ctrl[fmm2::kCtrlPos0];
    const int local_len = max(0, pos0 + n_tok - indexed_end);
    const int total = SINK + local_len;
    if (idx >= total) { return; }
    const int pos = (idx < SINK) ? idx : (indexed_end + (idx - SINK));
    if (pos < 0 || pos >= n_kv) { return; }
    const int64_t dst_r = (int64_t(kvh) * planar_stride + idx) * D;
    half2 h[2];
    load_kv_row4<KVQ8>(h, kbase + int64_t(pos) * nbk1 + int64_t(kvh) * nbk2, lane);
    half2 * kd = reinterpret_cast<half2 *>(k_planar + dst_r);
    kd[lane * 2] = h[0]; kd[lane * 2 + 1] = h[1];
    load_kv_row4<KVQ8>(h, vbase + int64_t(pos) * nbv1 + int64_t(kvh) * nbv2, lane);
    half2 * vd = reinterpret_cast<half2 *>(v_planar + dst_r);
    vd[lane * 2] = h[0]; vd[lane * 2 + 1] = h[1];
}

template <bool KVQ8>
__global__ void __launch_bounds__(256, 1) fmm2_prefill_kernel(
        const float * __restrict__ Q, int n_tok, int64_t nbq1, int64_t nbq2,
        const char * __restrict__ K, const char * __restrict__ V,
        int64_t nbk1, int64_t nbk2, int64_t nbv1, int64_t nbv2,
        int n_kv, float scale, int near_token_budget, int max_near_clusters, int max_near_2l,
        const char * __restrict__ state,
        const half * __restrict__ planar_k, const half * __restrict__ planar_v, int planar_stride,
        float * __restrict__ dst) {
#if __CUDA_ARCH__ == 700
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto (*q_smem)[STRIDE]  = reinterpret_cast<half2 (*)[STRIDE]>(smem_raw);
    auto (*kv_smem)[STRIDE] = q_smem + 256;
    float * c_score = reinterpret_cast<float *>(kv_smem + 32);
    auto * pg_ids = reinterpret_cast<uint16_t *>(c_score + M);
    auto * near_mask = reinterpret_cast<uint32_t *>(pg_ids + M);
    auto * near_list = reinterpret_cast<int32_t *>(near_mask + (M / 32));
    int & num_near_smem = *reinterpret_cast<int *>(near_list + 64);
    __shared__ int s_next_pg, s_best_p, s_n_pg;

    const int q_block = int(blockIdx.x);
    const int kv_head = int(blockIdx.y);
    const int warp    = int(threadIdx.x) >> 5;
    const int lane    = int(threadIdx.x) & 31;
    const int tid     = int(threadIdx.x);

    const int32_t * ctrl = reinterpret_cast<const int32_t *>(state);
    const int max_pages   = ctrl[fmm2::kCtrlMaxPages];
    const fmm2::layout_t L = fmm2::make_layout(max_pages);
    const head_view hs = get_head_view(const_cast<char *>(state), L, kv_head);
    const int indexed_end = max(SINK, ctrl[fmm2::kCtrlIndexedEnd]);
    const int pos0 = ctrl[fmm2::kCtrlPos0];

    const int cta_tok0   = q_block * 16;
    const int cta_tok1   = min(cta_tok0 + 15, n_tok - 1);
    const int cta_pos_hi = pos0 + cta_tok1;

    const int tok_local = lane >> 4;
    const int qh_local  = lane & 15;
    const int tok       = cta_tok0 + warp * 2 + tok_local;
    const int q_head    = kv_head * G + qh_local;
    const int my_max_kv = (tok < n_tok) ? (pos0 + tok) : -1;

    // q_smem[256][STRIDE]: row = token_in_cta * 16 + qh_local, from F32 Q [D, n_tok, n_head, 1]
    for (int r = 0; r < 32; ++r) {
        const int r_tok = warp * 2 + (r >> 4);
        const int r_qh  = kv_head * G + (r & 15);
        const int gt    = cta_tok0 + r_tok;
        half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
        if (gt < n_tok) {
            const float4 v = *reinterpret_cast<const float4 *>(
                    reinterpret_cast<const char *>(Q) + int64_t(gt) * nbq1 + int64_t(r_qh) * nbq2 + lane * 16);
            a0 = __floats2half2_rn(v.x, v.y);
            a1 = __floats2half2_rn(v.z, v.w);
        }
        q_smem[warp * 32 + r][lane * 2]     = a0;
        q_smem[warp * 32 + r][lane * 2 + 1] = a1;
    }
    for (int i = tid; i < M; i += 256) { c_score[i] = -1.0e30f; }
    if (tid < M / 32) { near_mask[tid] = 0u; }
    __syncthreads();

    const half2 z = __float2half2_rn(0.0f);
    half2 o_reg[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_reg[dt][0] = z; o_reg[dt][1] = z; o_reg[dt][2] = z; o_reg[dt][3] = z;
    }
    float my_m = -1.0e30f;
    float my_l = 0.0f;

    const int col_base     = lane & 2;
    const int cols[4]      = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4]    = {0, 1, 4, 5};
    const int idx_hi[4]    = {2, 3, 6, 7};
    const bool is_hi       = (lane & 2) != 0;
    const float scale_l2   = scale * LOG2E;
    const half2 * my_q     = &q_smem[warp * 32][0];

    // PHASE 1: exact sink [0, SINK) + local tail [indexed_end, cta_pos_hi]
    for (int base = 0; base < SINK; base += 32) {
        const int tv = min(32, SINK - base);
        const bool need_causal = (base + 31 > pos0 + cta_tok0);
        attend_planar_tile32(my_q, kv_smem, planar_k, planar_v, kv_head, planar_stride, base, base, tv,
                need_causal, my_max_kv, lane, is_hi, scale_l2, my_m, my_l, o_reg);
    }
    const int tail_end = cta_pos_hi + 1;
    for (int base = indexed_end; base < tail_end; base += 32) {
        const int tv           = min(32, tail_end - base);
        const int planar_row   = SINK + (base - indexed_end);
        const bool need_causal = (base + 31 > pos0 + cta_tok0);
        attend_planar_tile32(my_q, kv_smem, planar_k, planar_v, kv_head, planar_stride, planar_row, base, tv,
                need_causal, my_max_kv, lane, is_hi, scale_l2, my_m, my_l, o_reg);
    }

    // PHASE 2: one-pass ranking over all 512 clusters (Q@mu + log_count + isotropic cumulant trace)
    const float ref_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
    const float ref_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
    for (int cb = 0; cb < M; cb += 32) {
        float d0[8], d1[8], d2[8], d3[8];
        compute_32_mu_scores(my_q, kv_smem, hs.mu, cb, scale_l2, d0, d1, d2, d3);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = idx_lo[c], ih = idx_hi[c];
            const int c0 = cb + cols[c];
            const int c1 = c0 + 8, c2 = c0 + 16, c3 = c0 + 24;
            const float lc0 = hs.log_count[c0] * LOG2E + hs.trace[c0];
            const float lc1 = hs.log_count[c1] * LOG2E + hs.trace[c1];
            const float lc2 = hs.log_count[c2] * LOG2E + hs.trace[c2];
            const float lc3 = hs.log_count[c3] * LOG2E + hs.trace[c3];
            if (lc0 > -1e20f) { atomicMaxFloat(&c_score[c0], fmaxf(d0[il] + lc0 - ref_m_lo, d0[ih] + lc0 - ref_m_hi)); }
            if (lc1 > -1e20f) { atomicMaxFloat(&c_score[c1], fmaxf(d1[il] + lc1 - ref_m_lo, d1[ih] + lc1 - ref_m_hi)); }
            if (lc2 > -1e20f) { atomicMaxFloat(&c_score[c2], fmaxf(d2[il] + lc2 - ref_m_lo, d2[ih] + lc2 - ref_m_hi)); }
            if (lc3 > -1e20f) { atomicMaxFloat(&c_score[c3], fmaxf(d3[il] + lc3 - ref_m_lo, d3[ih] + lc3 - ref_m_hi)); }
        }
    }
    __syncthreads();

    const bool use_2level_pages = (indexed_end > 32768);
    if (tid == 0) {
        int picked = 0;
        int toks   = 0;
        const int lim      = use_2level_pages ? min(max_near_2l, max_near_clusters) : min(64, max_near_clusters);
        const int eff_budg = use_2level_pages ? min(near_token_budget, 64 * lim) : near_token_budget;
        while (picked < lim && toks < eff_budg) {
            float best_s = -1.0e29f;
            int best_c   = -1;
            for (int c = 0; c < M; ++c) {
                if ((near_mask[c >> 5] & (1u << (c & 31))) == 0u && c_score[c] > best_s) {
                    best_s = c_score[c];
                    best_c = c;
                }
            }
            if (best_c < 0 || best_s < -14.0f) { break; }
            near_mask[best_c >> 5] |= (1u << (best_c & 31));
            near_list[picked++] = best_c;
            const int c_cnt = hs.count[best_c];
            toks += use_2level_pages ? min(c_cnt, PS) : c_cnt;
        }
        num_near_smem = picked;
    }
    __syncthreads();

    // PHASE 3: far-field second-order isotropic cumulant over all non-near clusters
    for (int cb = 0; cb < M; cb += 32) {
        const uint32_t mword = near_mask[cb >> 5];
        if (mword == 0xffffffffu) { continue; }
        const bool alive_c =
            ((mword & (1u << lane)) == 0u) && (hs.count[cb + lane] > 0) && (c_score[cb + lane] > -18.0f);
        if (__ballot_sync(0xffffffffu, alive_c) == 0u) { continue; }
        float d0[8], d1[8], d2[8], d3[8];
        compute_32_mu_scores(my_q, kv_smem, hs.mu, cb, scale_l2, d0, d1, d2, d3);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = idx_lo[c], ih = idx_hi[c];
            const int k0 = cols[c], k1 = k0 + 8, k2 = k0 + 16, k3 = k0 + 24;
            const bool f0 = ((mword & (1u << k0)) == 0u) && (hs.count[cb + k0] > 0);
            const bool f1 = ((mword & (1u << k1)) == 0u) && (hs.count[cb + k1] > 0);
            const bool f2 = ((mword & (1u << k2)) == 0u) && (hs.count[cb + k2] > 0);
            const bool f3 = ((mword & (1u << k3)) == 0u) && (hs.count[cb + k3] > 0);
            const float lc0 = f0 ? (hs.log_count[cb + k0] * LOG2E + hs.trace[cb + k0]) : -1.0e30f;
            const float lc1 = f1 ? (hs.log_count[cb + k1] * LOG2E + hs.trace[cb + k1]) : -1.0e30f;
            const float lc2 = f2 ? (hs.log_count[cb + k2] * LOG2E + hs.trace[cb + k2]) : -1.0e30f;
            const float lc3 = f3 ? (hs.log_count[cb + k3] * LOG2E + hs.trace[cb + k3]) : -1.0e30f;
            d0[il] = f0 ? (d0[il] + lc0) : -1.0e30f; d0[ih] = f0 ? (d0[ih] + lc0) : -1.0e30f;
            d1[il] = f1 ? (d1[il] + lc1) : -1.0e30f; d1[ih] = f1 ? (d1[ih] + lc1) : -1.0e30f;
            d2[il] = f2 ? (d2[il] + lc2) : -1.0e30f; d2[ih] = f2 ? (d2[ih] + lc2) : -1.0e30f;
            d3[il] = f3 ? (d3[il] + lc3) : -1.0e30f; d3[ih] = f3 ? (d3[ih] + lc3) : -1.0e30f;
        }
        half2 pf0[4], pf1[4], pf2[4], pf3[4];
        fmm_softmax_update_32(d0, d1, d2, d3, lane, is_hi, my_m, my_l, o_reg, pf0, pf1, pf2, pf3);
        load_32_rows_f16_direct(kv_smem, hs.vmean, cb);
        __syncthreads();
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 vf[4];
            load_v(vf, &kv_smem[0][dt * 4], STRIDE);  mma_pv(o_reg[dt], pf0, vf);
            load_v(vf, &kv_smem[8][dt * 4], STRIDE);  mma_pv(o_reg[dt], pf1, vf);
            load_v(vf, &kv_smem[16][dt * 4], STRIDE); mma_pv(o_reg[dt], pf2, vf);
            load_v(vf, &kv_smem[24][dt * 4], STRIDE); mma_pv(o_reg[dt], pf3, vf);
        }
        __syncthreads();
    }

    // PHASE 4: exact near-field clusters (two-level page selection when indexed_end > 32K)
    const int n_near = num_near_smem;
    for (int ni = 0; ni < n_near; ++ni) {
        const int c = near_list[ni];
        if (!use_2level_pages || hs.count[c] <= PS) {
            int pg = hs.head_page[c];
            if (pg >= max_pages) { pg = -1; }
            int pg_steps = max_pages;
            while (pg >= 0 && pg_steps-- > 0) {
                const int plen = hs.page_len[pg];
                const int32_t * ptoks = hs.page_toks + int64_t(pg) * PS;
                for (int off = 0; off < plen; off += 32) {
                    const int tv = min(32, plen - off);
                    int pos_arr[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int r = warp + p * 8;
                        pos_arr[p] = (r < tv) ? ptoks[off + r] : 0;
                    }
                    attend_exact_tile32<KVQ8>(my_q, kv_smem, pos_arr, tv, false, my_max_kv, kv_head, warp, lane,
                            is_hi, scale_l2, K, nbk1, nbk2, V, nbv1, nbv2, my_m, my_l, o_reg);
                }
                pg = hs.page_next[pg];
            }
        } else {
            int cursor_pg = hs.head_page[c];
            if (cursor_pg >= max_pages) { cursor_pg = -1; }
            bool first_batch = true;
            int pg_batches = max_pages;
            while (cursor_pg >= 0 && pg_batches-- > 0) {
                if (tid == 0) {
                    int np = 0;
                    int pg = cursor_pg;
                    while (pg >= 0 && pg < max_pages && np < M) {
                        pg_ids[np]  = static_cast<uint16_t>(pg);
                        c_score[np] = -1.0e30f;
                        ++np;
                        pg = hs.page_next[pg];
                    }
                    s_n_pg    = np;
                    s_next_pg = pg;
                    s_best_p  = -1;
                }
                __syncthreads();
                const int n_pg = s_n_pg;
                cursor_pg      = s_next_pg;
                int best_p0    = -1;
                if (first_batch) {
                    const float cur_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
                    const float cur_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
                    for (int pb = 0; pb < n_pg; pb += 32) {
                        const int pvalid = min(32, n_pg - pb);
                        float d0[8], d1[8], d2[8], d3[8];
                        compute_32_page_mu_scores(my_q, kv_smem, hs.page_mu, pg_ids, pb, pvalid, scale_l2, d0, d1, d2, d3);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int il = idx_lo[j], ih = idx_hi[j];
                            const int i0 = pb + cols[j], i1 = i0 + 8, i2 = i0 + 16, i3 = i0 + 24;
                            if (i0 < n_pg) { const float ll = hs.page_log_len[pg_ids[i0]] * LOG2E; atomicMaxFloat(&c_score[i0], fmaxf(d0[il] + ll - cur_m_lo, d0[ih] + ll - cur_m_hi)); }
                            if (i1 < n_pg) { const float ll = hs.page_log_len[pg_ids[i1]] * LOG2E; atomicMaxFloat(&c_score[i1], fmaxf(d1[il] + ll - cur_m_lo, d1[ih] + ll - cur_m_hi)); }
                            if (i2 < n_pg) { const float ll = hs.page_log_len[pg_ids[i2]] * LOG2E; atomicMaxFloat(&c_score[i2], fmaxf(d2[il] + ll - cur_m_lo, d2[ih] + ll - cur_m_hi)); }
                            if (i3 < n_pg) { const float ll = hs.page_log_len[pg_ids[i3]] * LOG2E; atomicMaxFloat(&c_score[i3], fmaxf(d3[il] + ll - cur_m_lo, d3[ih] + ll - cur_m_hi)); }
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        int b0 = 0;
                        float s0 = -1e30f;
                        for (int i = 0; i < n_pg; ++i) {
                            if (c_score[i] > s0) { s0 = c_score[i]; b0 = i; }
                        }
                        s_best_p = b0;
                    }
                    __syncthreads();
                    best_p0 = s_best_p;
                }
                for (int pb = 0; pb < n_pg; pb += 32) {
                    const int pvalid = min(32, n_pg - pb);
                    float d0[8], d1[8], d2[8], d3[8];
                    compute_32_page_mu_scores(my_q, kv_smem, hs.page_mu, pg_ids, pb, pvalid, scale_l2, d0, d1, d2, d3);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int il = idx_lo[j], ih = idx_hi[j];
                        const int i0 = pb + cols[j], i1 = i0 + 8, i2 = i0 + 16, i3 = i0 + 24;
                        const bool f0 = (i0 < n_pg) && (i0 != best_p0);
                        const bool f1 = (i1 < n_pg) && (i1 != best_p0);
                        const bool f2 = (i2 < n_pg) && (i2 != best_p0);
                        const bool f3 = (i3 < n_pg) && (i3 != best_p0);
                        const float l0 = f0 ? (hs.page_log_len[pg_ids[i0]] * LOG2E) : -1e30f;
                        const float l1 = f1 ? (hs.page_log_len[pg_ids[i1]] * LOG2E) : -1e30f;
                        const float l2 = f2 ? (hs.page_log_len[pg_ids[i2]] * LOG2E) : -1e30f;
                        const float l3 = f3 ? (hs.page_log_len[pg_ids[i3]] * LOG2E) : -1e30f;
                        d0[il] = f0 ? (d0[il] + l0) : -1e30f; d0[ih] = f0 ? (d0[ih] + l0) : -1e30f;
                        d1[il] = f1 ? (d1[il] + l1) : -1e30f; d1[ih] = f1 ? (d1[ih] + l1) : -1e30f;
                        d2[il] = f2 ? (d2[il] + l2) : -1e30f; d2[ih] = f2 ? (d2[ih] + l2) : -1e30f;
                        d3[il] = f3 ? (d3[il] + l3) : -1e30f; d3[ih] = f3 ? (d3[ih] + l3) : -1e30f;
                    }
                    half2 pf0[4], pf1[4], pf2[4], pf3[4];
                    fmm_softmax_update_32(d0, d1, d2, d3, lane, is_hi, my_m, my_l, o_reg, pf0, pf1, pf2, pf3);
                    load_32_pages_f16_indirect(kv_smem, hs.page_vmean, pg_ids, pb, pvalid);
                    __syncthreads();
#pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        half2 vf[4];
                        load_v(vf, &kv_smem[0][dt * 4], STRIDE);  mma_pv(o_reg[dt], pf0, vf);
                        load_v(vf, &kv_smem[8][dt * 4], STRIDE);  mma_pv(o_reg[dt], pf1, vf);
                        load_v(vf, &kv_smem[16][dt * 4], STRIDE); mma_pv(o_reg[dt], pf2, vf);
                        load_v(vf, &kv_smem[24][dt * 4], STRIDE); mma_pv(o_reg[dt], pf3, vf);
                    }
                    __syncthreads();
                }
                if (first_batch && best_p0 >= 0) {
                    const int pg = int(pg_ids[best_p0]);
                    const int plen = hs.page_len[pg];
                    const int32_t * ptoks = hs.page_toks + int64_t(pg) * PS;
                    for (int off = 0; off < plen; off += 32) {
                        const int tv = min(32, plen - off);
                        int pos_arr[4];
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int r = warp + p * 8;
                            pos_arr[p] = (r < tv) ? ptoks[off + r] : 0;
                        }
                        attend_exact_tile32<KVQ8>(my_q, kv_smem, pos_arr, tv, false, my_max_kv, kv_head, warp, lane,
                                is_hi, scale_l2, K, nbk1, nbk2, V, nbv1, nbv2, my_m, my_l, o_reg);
                    }
                }
                first_batch = false;
            }
        }
    }

    if (tok < n_tok) {
        const float inv_l = (my_l > 0.0f) ? __fdividef(1.0f, my_l) : 0.0f;
        float * out = dst + (int64_t(tok) * (KVH * G) + q_head) * D;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const float2 o = __half22float2(o_reg[dt][l]);
                *reinterpret_cast<float2 *>(out + (dt * 4 + l) * 2) = make_float2(o.x * inv_l, o.y * inv_l);
            }
        }
    }
#else
    (void) Q; (void) n_tok; (void) nbq1; (void) nbq2; (void) K; (void) V; (void) nbk1; (void) nbk2;
    (void) nbv1; (void) nbv2; (void) n_kv; (void) scale; (void) state; (void) planar_k; (void) planar_v;
    (void) near_token_budget; (void) max_near_clusters; (void) max_near_2l;
    (void) planar_stride; (void) dst;
#endif
}

} // namespace fmm2k

bool ggml_cuda_fattn_fmm2_applies(const ggml_tensor * dst, int device) {
    static const bool on = [] { const char * e = getenv("LLAMA_MUSE_FMM2"); return !e || atoi(e) != 0; }();
    static const int min_tok = [] { const char * e = getenv("LLAMA_MUSE_FMM2_MIN_TOK"); return e ? atoi(e) : 17; }();
    if (!on || dst->op != GGML_OP_FLASH_ATTN_EXT || dst->src[9] == nullptr || dst->src[6] != nullptr) {
        return false;
    }
    if (ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * state = dst->src[9];
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f || sinks != nullptr || ggml_get_op_params_i32(dst, 4) != 0) {
        return false;
    }
    const bool kv_q8 = K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0;
    if (Q->type != GGML_TYPE_F32 || state->type != GGML_TYPE_I8 ||
            !((K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) || kv_q8)) {
        return false;
    }
    if (Q->ne[0] != fmm2k::D || K->ne[0] != fmm2k::D || V->ne[0] != fmm2k::D || Q->ne[1] < min_tok) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (K->ne[2] != fmm2k::KVH || Q->ne[2] != fmm2k::QH || V->ne[2] != fmm2k::KVH || V->ne[1] != K->ne[1] || K->ne[1] < 128) {
        return false;
    }
    // the index assumes K and V share the [D, head, cell] cache layout (not a transposed V)
    if (V->nb[1] != K->nb[1] || V->nb[2] != K->nb[2]) {
        return false;
    }
    const size_t kv_ts = kv_q8 ? ggml_type_size(GGML_TYPE_Q8_0) : sizeof(half);
    if (K->nb[0] != kv_ts || V->nb[0] != kv_ts) {
        return false;
    }
    if ((uintptr_t) Q->data % 16 != 0 || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0) {
        return false;
    }
    const size_t kv_align = kv_q8 ? 2 : 8;
    for (const ggml_tensor * t : { K, V }) {
        if ((uintptr_t) t->data % kv_align != 0 || t->nb[1] % kv_align != 0 || t->nb[2] % kv_align != 0) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_flash_attn_ext_fmm2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * state = dst->src[9];
    cudaStream_t stream = ctx.stream();
    const int n_tok  = (int) Q->ne[1];
    const int n_kv   = (int) K->ne[1];
    const bool kv_q8 = K->type == GGML_TYPE_Q8_0;
    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    static const int near_budget = [] { const char * e = getenv("LLAMA_MUSE_FMM2_NEAR"); return e ? atoi(e) : 2048; }();
    static const int max_near    = [] { const char * e = getenv("LLAMA_MUSE_FMM2_MAX_NEAR"); return e ? atoi(e) : 64; }();
    static const int max_near_2l = [] { const char * e = getenv("LLAMA_MUSE_FMM2_MAX_NEAR_2L"); return e ? atoi(e) : 32; }();
    const int planar_rows = n_tok + 128;

    ggml_cuda_pool_alloc<half> k_plane(ctx.pool(), size_t(fmm2k::KVH) * planar_rows * fmm2k::D);
    ggml_cuda_pool_alloc<half> v_plane(ctx.pool(), size_t(fmm2k::KVH) * planar_rows * fmm2k::D);

    CUDA_SET_SHARED_MEMORY_LIMIT((fmm2k::fmm2_prefill_kernel<false>), fmm2k::kSmemBytes);
    CUDA_SET_SHARED_MEMORY_LIMIT((fmm2k::fmm2_prefill_kernel<true>),  fmm2k::kSmemBytes);
    const dim3 pgrid((unsigned) planar_rows, fmm2k::KVH, 1);
    const dim3 grid((unsigned) ((n_tok + 15) / 16), fmm2k::KVH, 1);
    if (kv_q8) {
        fmm2k::fmm2_dequant_local_kv_planar_kernel<true><<<pgrid, 32, 0, stream>>>(
                (const char *) state->data, n_tok, n_kv,
                (const char *) K->data, K->nb[1], K->nb[2], (const char *) V->data, V->nb[1], V->nb[2],
                planar_rows, k_plane.get(), v_plane.get());
        fmm2k::fmm2_prefill_kernel<true><<<grid, 256, fmm2k::kSmemBytes, stream>>>(
                (const float *) Q->data, n_tok, Q->nb[1], Q->nb[2],
                (const char *) K->data, (const char *) V->data, K->nb[1], K->nb[2], V->nb[1], V->nb[2],
                n_kv, scale, near_budget, max_near, max_near_2l, (const char *) state->data, k_plane.get(), v_plane.get(),
                planar_rows, (float *) dst->data);
    } else {
        fmm2k::fmm2_dequant_local_kv_planar_kernel<false><<<pgrid, 32, 0, stream>>>(
                (const char *) state->data, n_tok, n_kv,
                (const char *) K->data, K->nb[1], K->nb[2], (const char *) V->data, V->nb[1], V->nb[2],
                planar_rows, k_plane.get(), v_plane.get());
        fmm2k::fmm2_prefill_kernel<false><<<grid, 256, fmm2k::kSmemBytes, stream>>>(
                (const float *) Q->data, n_tok, Q->nb[1], Q->nb[2],
                (const char *) K->data, (const char *) V->data, K->nb[1], K->nb[2], V->nb[1], V->nb[2],
                n_kv, scale, near_budget, max_near, max_near_2l, (const char *) state->data, k_plane.get(), v_plane.get(),
                planar_rows, (float *) dst->data);
    }
    CUDA_CHECK(cudaGetLastError());
    if (getenv("LLAMA_MUSE_FMM2_DEBUG") != nullptr) {
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t ctrl[6] = {0};
        CUDA_CHECK(cudaMemcpy(ctrl, state->data, sizeof(ctrl), cudaMemcpyDeviceToHost));
        float sample[4] = {0};
        CUDA_CHECK(cudaMemcpy(sample, dst->data, sizeof(sample), cudaMemcpyDeviceToHost));
        GGML_LOG_WARN("fmm2: n_tok=%d n_kv=%d q8=%d ctrl=[np0=%d np1=%d mp=%d ie=%d pos0=%d] dst=%g %g %g %g\n",
                n_tok, n_kv, (int) kv_q8, ctrl[0], ctrl[1], ctrl[2], ctrl[3], ctrl[4],
                sample[0], sample[1], sample[2], sample[3]);
    }
}

void ggml_cuda_fmm2_reset_device(ggml_tensor * state, int64_t kv_size, int device, cudaStream_t stream, bool sync) {
    ggml_cuda_set_device(device);
    const size_t expect = fmm2::arena_bytes(kv_size);
    const size_t have   = (size_t) ggml_nelements(state);
    if (expect > have) {
        GGML_LOG_WARN("fmm2: state tensor too small (%zu < %zu), skipping reset\n", have, expect);
        return;
    }
    fmm2k::fmm2_reset_kernel<<<256, 256, 0, stream>>>((char *) state->data, kv_size);
    CUDA_CHECK(cudaGetLastError());
    if (sync) {
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

bool ggml_cuda_fmm2_ingest_ctx(ggml_backend_cuda_context & ctx, ggml_tensor * state, ggml_tensor * k, ggml_tensor * v,
        int64_t pos_begin, int64_t pos_end, int64_t * seeded_io, int64_t pos0, int64_t kv_size) {
    if (state == nullptr || k == nullptr || v == nullptr || seeded_io == nullptr) {
        return false;
    }
    if (state->type != GGML_TYPE_I8 || pos_end < pos_begin || pos_begin < 0) {
        return false;
    }
    const bool kv_q8 = k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0;
    if (!((k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16) || kv_q8) || k->ne[0] != 256 || v->ne[0] != 256) {
        return false;
    }
    const fmm2::layout_t L = fmm2::make_layout_kv(kv_size);
    if (L.total > (size_t) ggml_nelements(state)) {
        return false;
    }
    ggml_cuda_set_device(ctx.device);
    cudaStream_t stream = ctx.stream();

    // always publish indexed_end (pos_end) and pos0 for the attention kernels of this ubatch
    int32_t ctrl_vals[2] = { (int32_t) pos_end, (int32_t) pos0 };
    CUDA_CHECK(cudaMemcpyAsync((char *) state->data + sizeof(int32_t) * fmm2::kCtrlIndexedEnd, ctrl_vals,
            sizeof(ctrl_vals), cudaMemcpyHostToDevice, stream));
    if (pos_end <= pos_begin) {
        return true;
    }
    const int count = (int) (pos_end - pos_begin);
    const int64_t nbk1 = k->nb[1], nbk2 = k->nb[1] / 2;
    const int64_t nbv1 = v->nb[1], nbv2 = v->nb[1] / 2;
    const char * kb = (const char *) k->data;
    const char * vb = (const char *) v->data;
    char * state_base = (char *) state->data;

    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const size_t sz_kd  = al(size_t(count) * fmm2k::D * 2);
    const size_t sz_dot = al(size_t(count) * fmm2k::M * 2);
    const size_t sz_asg = al(size_t(count) * 4);
    const size_t sz_hst = al(size_t(fmm2k::M + 1) * 4);
    const size_t need   = sz_kd + sz_dot + sz_asg * 2 + sz_hst * 3;
    ggml_cuda_pool_alloc<uint8_t> ws(ctx.pool(), need);
    uint8_t * wb = ws.get();
    half *    k_dense = reinterpret_cast<half *>   (wb);
    half *    dots    = reinterpret_cast<half *>   (wb + sz_kd);
    int32_t * assign  = reinterpret_cast<int32_t *>(wb + sz_kd + sz_dot);
    int32_t * bpos    = reinterpret_cast<int32_t *>(wb + sz_kd + sz_dot + sz_asg);
    int32_t * hist    = reinterpret_cast<int32_t *>(wb + sz_kd + sz_dot + sz_asg * 2);
    int32_t * offsets = reinterpret_cast<int32_t *>(wb + sz_kd + sz_dot + sz_asg * 2 + sz_hst);
    int32_t * cursors = reinterpret_cast<int32_t *>(wb + sz_kd + sz_dot + sz_asg * 2 + sz_hst * 2);

    cublasHandle_t cublas = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const float alpha = 1.0f, beta = 0.0f;

    const unsigned nblk_scatter = (unsigned) ((count + 255) / 256);
    for (int h = 0; h < fmm2k::KVH; ++h) {
        if (kv_q8) {
            fmm2k::fmm2_dequant_k_range_kernel<true><<<(unsigned) count, 32, 0, stream>>>(
                    (int) pos_begin, count, h, kb, nbk1, nbk2, k_dense);
        } else {
            fmm2k::fmm2_dequant_k_range_kernel<false><<<(unsigned) count, 32, 0, stream>>>(
                    (int) pos_begin, count, h, kb, nbk1, nbk2, k_dense);
        }
        half * cent = reinterpret_cast<half *>(state_base + L.cent + size_t(h) * L.head_stride);
        auto assign_and_bucket = [&]() {
            CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    fmm2k::M, count, fmm2k::D, &alpha,
                    cent, CUDA_R_16F, fmm2k::D, k_dense, CUDA_R_16F, fmm2k::D,
                    &beta, dots, CUDA_R_16F, fmm2k::M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUDA_CHECK(cudaMemsetAsync(hist, 0, fmm2k::M * sizeof(int32_t), stream));
            fmm2k::fmm2_argmax512_hist_kernel<<<(unsigned) count, 32, 0, stream>>>(
                    dots, count, assign, hist);
            fmm2k::fmm2_prefix_sum512_kernel<<<1, 1, 0, stream>>>(hist, offsets, cursors);
            fmm2k::fmm2_scatter_buckets_kernel<<<nblk_scatter, 256, 0, stream>>>(
                    assign, (int) pos_begin, count, cursors, bpos);
        };
        if (*seeded_io == 0) {
            fmm2k::fmm2_seed_centroids_kernel<<<fmm2k::M, 32, 0, stream>>>(k_dense, count, cent);
            for (int it = 0; it < 2; ++it) {
                assign_and_bucket();
                fmm2k::fmm2_lloyd_update_centroids_kernel<<<fmm2k::M, 32, 0, stream>>>(
                        k_dense, (int) pos_begin, offsets, bpos, cent);
            }
        }
        assign_and_bucket();
        if (kv_q8) {
            fmm2k::fmm2_commit_clusters_kernel<true><<<fmm2k::M, 32, 0, stream>>>(
                    state_base, L, h, kb, nbk1, nbk2, vb, nbv1, nbv2, offsets, bpos);
        } else {
            fmm2k::fmm2_commit_clusters_kernel<false><<<fmm2k::M, 32, 0, stream>>>(
                    state_base, L, h, kb, nbk1, nbk2, vb, nbv1, nbv2, offsets, bpos);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    *seeded_io = 1;
    return true;
}

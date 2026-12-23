#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Muse-Glimmer (D=128, GQA=16) streaming verify kernel for Volta: 4 warps per CTA, each warp owns 2 tokens x 16
// query heads (32 rows), all warps share one 8-key K/V tile. Reads F16 or Q8_0 KV directly (no F16 cache copy) and
// honours a whole-cache decode graph's used-key count (src[6]). Split-K across CTAs, then a merge kernel writes F32.

namespace fvg {
constexpr int D = 128;
constexpr int G = 16;
constexpr int NW = 4;
constexpr int NTH = NW*32;
constexpr int SSTRIDE = 65; // half2 per row (64 half2 + 1 pad)

__device__ __forceinline__ int qp_i() { return threadIdx.x & 31; }
__device__ __forceinline__ int k_i()  { const int lane = threadIdx.x & 31; return ((lane / 16) * 4) + (lane % 4); }
__device__ __forceinline__ int v_i(const int l) { const int lane = threadIdx.x & 31; return ((l / 2) * 4) + (lane % 4); }
__device__ __forceinline__ int v_j(const int l) { const int lane = threadIdx.x & 31; return ((lane / 16) * 2) + (l % 2); }

__device__ __forceinline__ void load_qp(half2 (&dst)[4], const half2* __restrict__ base, const int stride) {
    const int row = qp_i();
#pragma unroll
    for (int l = 0; l < 4; ++l) { dst[l] = base[row * stride + l]; }
}
__device__ __forceinline__ void load_k(half2 (&dst)[4], const half2* __restrict__ base, const int stride) {
    const int row = k_i();
#pragma unroll
    for (int l = 0; l < 4; ++l) { dst[l] = base[row * stride + l]; }
}
__device__ __forceinline__ void load_v(half2 (&dst)[4], const half2* __restrict__ base, const int stride) {
#pragma unroll
    for (int l = 0; l < 4; ++l) { dst[l] = base[v_i(l) * stride + v_j(l)]; }
}

__device__ __forceinline__ void mma_qk(float (&d)[8], const half2 (&q)[4], const half2 (&k)[4]) {
    const int* A = reinterpret_cast<const int*>(q);
    const int* B = reinterpret_cast<const int*>(k);
    int* C = reinterpret_cast<int*>(d);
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
    const int* A = reinterpret_cast<const int*>(p);
    const int* B = reinterpret_cast<const int*>(v);
    int* C = reinterpret_cast<int*>(pv);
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
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 4) {
        p[l0 / 2 + 0] = __floats2half2_rn(d[l0 + 0], d[l0 + 1]);
        p[l0 / 2 + 1] = __floats2half2_rn(d[l0 + 2], d[l0 + 3]);
        const int lane = threadIdx.x & 31;
        const int swap_idx = l0 / 2 + (((lane % 4) / 2) ^ 1);
        p[swap_idx] = __shfl_xor_sync(0xFFFFFFFFu, p[swap_idx], 2, 32);
    }
}

template <bool KVQ8>
__device__ __forceinline__ void load_kv_row(half2* __restrict__ dst, const char* __restrict__ base, const int lane) {
    if constexpr (!KVQ8) {
        const uint2 v = __ldg(reinterpret_cast<const uint2 *>(base) + lane);
        const half2* h = reinterpret_cast<const half2 *>(&v);
        dst[lane * 2]     = h[0];
        dst[lane * 2 + 1] = h[1];
    } else {
        const int blk = lane >> 3;
        const char* bp = base + 34 * blk;
        const half d = __ushort_as_half(__ldg(reinterpret_cast<const unsigned short *>(bp)));
        const unsigned char* qs = reinterpret_cast<const unsigned char *>(bp + 2 + 4 * (lane & 7));
        const float df = __half2float(d);
        const int b0 = (int) (int8_t) __ldg(qs + 0);
        const int b1 = (int) (int8_t) __ldg(qs + 1);
        const int b2 = (int) (int8_t) __ldg(qs + 2);
        const int b3 = (int) (int8_t) __ldg(qs + 3);
        dst[lane * 2]     = __floats2half2_rn(b0 * df, b1 * df);
        dst[lane * 2 + 1] = __floats2half2_rn(b2 * df, b3 * df);
    }
}

__device__ __forceinline__ void qk8_softmax_masked(
        const half2 * __restrict__ q_tile, const half2 * __restrict__ k_tile,
        const int kv_base, const int kv_valid, const int n_kv_used,
        const half* __restrict__ mask, const int64_t nbm1, const int tok0, const int n_tok,
        const float scale, float& my_m, float& my_l, half2 (&o_reg)[16][4], half2 (&p_frag)[4]) {
    const int lane = threadIdx.x & 31;
    const int my_tok = tok0 + (lane >> 4);
    float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 q_frag[4], k_frag[4];
        load_qp(q_frag, q_tile + dt * 4, SSTRIDE);
        load_k(k_frag, k_tile + dt * 4, SSTRIDE);
        mma_qk(d, q_frag, k_frag);
    }
    const int col_base = lane & 2;
    const int cols[4] = { col_base + 0, col_base + 1, col_base + 4, col_base + 5 };
    const int idx_lo[4] = {0, 1, 4, 5};
    const int idx_hi[4] = {2, 3, 6, 7};
    float m_lo = -1.0e30f, m_hi = -1.0e30f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int key = kv_base + cols[c];
        const bool ok = (my_tok < n_tok) && (cols[c] < kv_valid) && (key < n_kv_used);
        const float mv = ok ? 1.4426950408889634f * __half2float(__ldg(mask + (int64_t) my_tok * nbm1 + key)) : -INFINITY;
        const float vlo = ok ? fmaf(d[idx_lo[c]], scale, mv) : -INFINITY;
        const float vhi = ok ? fmaf(d[idx_hi[c]], scale, mv) : -INFINITY;
        d[idx_lo[c]] = vlo;
        d[idx_hi[c]] = vhi;
        m_lo = fmaxf(m_lo, vlo);
        m_hi = fmaxf(m_hi, vhi);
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
        const float plo = (d[idx_lo[c]] > -1.0e29f) ? __expf(d[idx_lo[c]] - new_m_lo) : 0.0f;
        const float phi = (d[idx_hi[c]] > -1.0e29f) ? __expf(d[idx_hi[c]] - new_m_hi) : 0.0f;
        d[idx_lo[c]] = plo;
        d[idx_hi[c]] = phi;
        sum_lo += plo;
        sum_hi += phi;
    }
    sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
    sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
    const bool is_hi = (lane & 2) != 0;
    const float new_m = is_hi ? new_m_hi : new_m_lo;
    const float rsum  = is_hi ? sum_hi : sum_lo;
    const float alpha = (my_m > -1.0e29f && new_m > -1.0e29f) ? __expf(my_m - new_m) : 0.0f;
    const half2 ah2 = __float2half2_rn(alpha);
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_reg[dt][0] = __hmul2(o_reg[dt][0], ah2);
        o_reg[dt][1] = __hmul2(o_reg[dt][1], ah2);
        o_reg[dt][2] = __hmul2(o_reg[dt][2], ah2);
        o_reg[dt][3] = __hmul2(o_reg[dt][3], ah2);
    }
    my_l = my_l * alpha + rsum;
    my_m = new_m;
    softmax_to_half2(p_frag, d);
}

template <bool KVQ8, int NW = NW>
__global__ void __launch_bounds__(NW * 32, NW == 4 ? 2 : 1) verify_gqa16(
        const float * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const half * __restrict__ mask, half * __restrict__ split_o, float * __restrict__ split_m,
        float * __restrict__ split_l, const int n_tok, const int n_head, const int n_kv_heads,
        const int64_t nbq1, const int64_t nbq2, const int64_t nbk1, const int64_t nbk2,
        const int64_t nbv1, const int64_t nbv2, const int64_t nbm1, const int n_kv,
        const int32_t * __restrict__ kv_count, const int nsplit, const float scale,
        const float * __restrict__ box_min, const float * __restrict__ box_max,
        const int box_n_embd, const int box_min_kv, const float box_thresh) {
#if __CUDA_ARCH__ == 700
    constexpr int TPC = NW * 2; // tokens per CTA
    extern __shared__ __align__(16) unsigned char smem_raw[];
    half2 (*q_smem)[32][SSTRIDE] = reinterpret_cast<half2 (*)[32][SSTRIDE]>(smem_raw);
    half2 (*kv_smem)[SSTRIDE]    = reinterpret_cast<half2 (*)[SSTRIDE]>(smem_raw + sizeof(half2) * NW * 32 * SSTRIDE);
    __shared__ int s_kv_end;

    const int split = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int grp   = blockIdx.z;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int tok0  = grp * TPC + warp * 2;
    const int n_kv_used = kv_count ? *kv_count : n_kv;

    for (int r = 0; r < 32; ++r) {
        const int r_tok = grp * TPC + warp * 2 + (r >> 4);
        const int r_qh  = kvh * 16 + (r & 15);
        half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
        if (r_tok < n_tok) {
            const float4 v = *(const float4 *) ((const char *) Q + r_tok * nbq1 + r_qh * nbq2 + lane * 16);
            a0 = __floats2half2_rn(v.x, v.y);
            a1 = __floats2half2_rn(v.z, v.w);
        }
        q_smem[warp][r][lane * 2]     = a0;
        q_smem[warp][r][lane * 2 + 1] = a1;
    }

    // the last key any token of this CTA can see (mask is -inf beyond it), so early prompt groups do not stream the whole cache
    if (tid == 0) {
        const int tok_last = min(grp * TPC + TPC - 1, n_tok - 1);
        int end = n_kv_used;
        while (end > 0) {
            const int key = end - 1;
            bool any = false;
            for (int t = grp * TPC; t <= tok_last; ++t) {
                if (__half2float(__ldg(mask + (int64_t) t * nbm1 + key)) > -1.0e29f) { any = true; break; }
            }
            if (any) { break; }
            --end;
        }
        s_kv_end = end;
    }
    __syncthreads();
    const int n_kv_eff = s_kv_end;

    half2 o_reg[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_reg[dt][0] = __float2half2_rn(0.0f);
        o_reg[dt][1] = __float2half2_rn(0.0f);
        o_reg[dt][2] = __float2half2_rn(0.0f);
        o_reg[dt][3] = __float2half2_rn(0.0f);
    }
    float my_m = -1.0e30f;
    float my_l = 0.0f;

    const bool active = tok0 < n_tok;

    auto process8 = [&](const int kv_base, const int valid) {
#pragma unroll
        for (int r = warp; r < 8; r += NW) {
            if (r < valid) {
                const char* kp = K + (int64_t) kvh * nbk2 + (int64_t) (kv_base + r) * nbk1;
                load_kv_row<KVQ8>(kv_smem[r], kp, lane);
            } else {
                kv_smem[r][lane * 2]     = __float2half2_rn(0.0f);
                kv_smem[r][lane * 2 + 1] = __float2half2_rn(0.0f);
            }
        }
        __syncthreads();
        half2 p_frag[4];
        if (active) {
            qk8_softmax_masked(&q_smem[warp][0][0], &kv_smem[0][0], kv_base, valid, n_kv_eff, mask, nbm1, tok0, n_tok,
                               scale, my_m, my_l, o_reg, p_frag);
        }
        __syncthreads();
#pragma unroll
        for (int r = warp; r < 8; r += NW) {
            if (r < valid) {
                const char* vp = V + (int64_t) kvh * nbv2 + (int64_t) (kv_base + r) * nbv1;
                load_kv_row<KVQ8>(kv_smem[r], vp, lane);
            } else {
                kv_smem[r][lane * 2]     = __float2half2_rn(0.0f);
                kv_smem[r][lane * 2 + 1] = __float2half2_rn(0.0f);
            }
        }
        __syncthreads();
        if (active) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                half2 v_frag[4];
                load_v(v_frag, &kv_smem[0][dt * 4], SSTRIDE);
                mma_pv(o_reg[dt], p_frag, v_frag);
            }
        }
        __syncthreads();
    };

    const bool use_box = box_min != nullptr && box_max != nullptr && n_kv_eff >= box_min_kv;
    if (!use_box) {
        const int blocks8 = (n_kv_eff + 7) >> 3;
        const int b0 = (int) (((int64_t) blocks8 * split) / nsplit);
        const int b1 = (int) (((int64_t) blocks8 * (split + 1)) / nsplit);
        for (int b = b0; b < b1; ++b) {
            process8(b * 8, min(8, n_kv_eff - b * 8));
        }
    } else {
        // exact interval-box pruning: page p of 64 cells is skipped when its exact dot-product upper bound
        // (sum_d max(q_d*min_d, q_d*max_d)) is below the running maximum by more than -box_thresh (e^-18 < F16 eps).
        // pages run newest first, so each split has a high maximum after its first page.
        const int npages = (n_kv_eff + 63) >> 6;
        for (int p = npages - 1 - split; p >= 0; p -= nsplit) {
            int need = 0;
            if (active) {
                const float * bmin = box_min + (int64_t) p * box_n_embd + kvh * D;
                const float * bmax = box_max + (int64_t) p * box_n_embd + kvh * D;
                const half2 * qrow = &q_smem[warp][lane][0];
                const float4 * mn4 = reinterpret_cast<const float4 *>(bmin);
                const float4 * mx4 = reinterpret_cast<const float4 *>(bmax);
                float ub = 0.0f;
#pragma unroll
                for (int k = 0; k < D / 4; ++k) {
                    const float4 mn = __ldg(mn4 + k);
                    const float4 mx = __ldg(mx4 + k);
                    const float2 qa = __half22float2(qrow[2 * k]);
                    const float2 qb = __half22float2(qrow[2 * k + 1]);
                    ub += fmaxf(qa.x * mn.x, qa.x * mx.x) + fmaxf(qa.y * mn.y, qa.y * mx.y)
                        + fmaxf(qb.x * mn.z, qb.x * mx.z) + fmaxf(qb.y * mn.w, qb.y * mx.w);
                }
                need = (tok0 + (lane >> 4) < n_tok) && (ub * scale - my_m > box_thresh);
            }
            if (!__syncthreads_or(need)) {
                continue;
            }
            const int kv_page = p << 6;
            const int valid = min(64, n_kv_eff - kv_page);
            for (int off = 0; off < valid; off += 8) {
                process8(kv_page + off, min(8, valid - off));
            }
        }
    }

    const int tok = tok0 + (lane >> 4);
    if (tok < n_tok) {
        const int q_head = kvh * 16 + (lane & 15);
        const int64_t slot = ((int64_t) (tok * n_head + q_head) * nsplit) + split;
        split_m[slot] = my_m;
        split_l[slot] = my_l;
        uint4* dst = reinterpret_cast<uint4 *>(split_o + slot * D);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            dst[dt] = *reinterpret_cast<const uint4 *>(&o_reg[dt][0]);
        }
    }
#else
    (void) Q; (void) K; (void) V; (void) mask; (void) split_o; (void) split_m; (void) split_l;
    (void) n_tok; (void) n_head; (void) n_kv_heads; (void) nbq1; (void) nbq2; (void) nbk1; (void) nbk2;
    (void) nbv1; (void) nbv2; (void) nbm1; (void) n_kv; (void) kv_count; (void) nsplit; (void) scale;
    (void) box_min; (void) box_max; (void) box_n_embd; (void) box_min_kv; (void) box_thresh;
#endif
}

__global__ void merge_splits(const half * __restrict__ split_o, const float * __restrict__ split_m,
                             const float * __restrict__ split_l, float * __restrict__ dst,
                             const int nsplit) {
    const int row = blockIdx.x;
    const int dim = threadIdx.x;
    const int64_t base_slot = (int64_t) row * nsplit;
    float mx = -1.0e30f;
    for (int s = 0; s < nsplit; ++s) {
        mx = fmaxf(mx, split_m[base_slot + s]);
    }
    float sum = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        const float m = split_m[base_slot + s];
        if (m > -1.0e29f) { sum += split_l[base_slot + s] * __expf(m - mx); }
    }
    float acc = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        const float m = split_m[base_slot + s];
        if (m > -1.0e29f) {
            const float w = __expf(m - mx);
            acc += __half2float(split_o[(base_slot + s) * D + dim]) * w;
        }
    }
    dst[(int64_t) row * D + dim] = acc / sum;
}
} // namespace fvg

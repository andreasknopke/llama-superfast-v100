// Muse-Glimmer D=128 GQA=16 streaming verify kernel for Volta (fattn-verify-gqa16.cuh)
#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-verify-gqa16.cuh"

static int fvg_min_keys() {
    static const int v = [] { const char * e = getenv("LLAMA_FATTN_VERIFY_GQA16"); return e ? atoi(e) : 4096; }();
    return v;
}

// exact interval-box pruning of the 13 global NoPE layers (LLAMA_FVG_BOX_PRUNE=0 turns it off)
static int fvg_box_min_kv() {
    static const int v = [] { const char * e = getenv("LLAMA_FVG_BOX_MIN_KV"); return e ? atoi(e) : 2048; }();
    return v;
}
static float fvg_box_thresh() {
    static const float v = [] { const char * e = getenv("LLAMA_FVG_BOX_THRESH"); return e ? (float) atof(e) : -18.0f; }();
    return v;
}

bool ggml_cuda_fattn_verify_gqa16_applies(const ggml_tensor * dst, int device) {
    if (fvg_min_keys() <= 0 || dst->op != GGML_OP_FLASH_ATTN_EXT || dst->src[6] == nullptr) {
        return false;
    }
    if (ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f || sinks != nullptr || ggml_get_op_params_i32(dst, 4) != 0) {
        return false;
    }
    const bool kv_q8 = K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0;
    if (Q->type != GGML_TYPE_F32 || !((K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) || kv_q8) ||
            !mask || mask->type != GGML_TYPE_F16) {
        return false;
    }
    if (Q->ne[0] != fvg::D || K->ne[0] != fvg::D || V->ne[0] != fvg::D) {
        return false;
    }
    if (Q->ne[1] < 1 || Q->ne[1] > 16 || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (K->ne[2] == 0 || Q->ne[2] != fvg::G * K->ne[2] || V->ne[2] != K->ne[2] || V->ne[1] != K->ne[1]) {
        return false;
    }
    if (K->ne[1] < fvg_min_keys() || K->ne[1] % FATTN_KQ_STRIDE != 0) {
        return false;
    }
    if (mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1) {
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
    return mask->nb[0] == sizeof(half) && mask->nb[1] % sizeof(half) == 0;
}

bool ggml_cuda_fattn_prefill_gqa16_applies(const ggml_tensor * dst, int device) {
    static const bool on = [] { const char * e = getenv("LLAMA_FATTN_PREFILL_GQA16"); return e != nullptr && atoi(e) != 0; }();
    if (!on || dst->op != GGML_OP_FLASH_ATTN_EXT || dst->src[6] != nullptr) {
        return false;
    }
    if (ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f || sinks != nullptr || ggml_get_op_params_i32(dst, 4) != 0) {
        return false;
    }
    const bool kv_q8 = K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0;
    if (Q->type != GGML_TYPE_F32 || !((K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) || kv_q8) ||
            !mask || mask->type != GGML_TYPE_F16) {
        return false;
    }
    if (Q->ne[0] != fvg::D || K->ne[0] != fvg::D || V->ne[0] != fvg::D || Q->ne[1] < 17) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || K->ne[1] < 256) {
        return false;
    }
    if (K->ne[2] == 0 || Q->ne[2] != fvg::G * K->ne[2] || V->ne[2] != K->ne[2] || V->ne[1] != K->ne[1]) {
        return false;
    }
    if (mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1) {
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
    return mask->nb[0] == sizeof(half) && mask->nb[1] % sizeof(half) == 0;
}

void ggml_cuda_flash_attn_ext_verify_gqa16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    cudaStream_t stream = ctx.stream();
    const int id  = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const int n_tok  = (int) Q->ne[1];
    const int n_head = (int) Q->ne[2];
    const int nkvh   = (int) K->ne[2];
    const int n_kv   = (int) K->ne[1];
    const bool kv_q8 = K->type == GGML_TYPE_Q8_0;
    const int32_t * kv_count = dst->src[6] ? (const int32_t *) dst->src[6]->data : nullptr;
    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    constexpr size_t smem4 = (size_t) (4 * 32 + 8) * fvg::SSTRIDE * sizeof(half2);
    CUDA_SET_SHARED_MEMORY_LIMIT((fvg::verify_gqa16<false, 4>), smem4);
    CUDA_SET_SHARED_MEMORY_LIMIT((fvg::verify_gqa16<true,  4>), smem4);
    static int occ[2] = {0, 0};
    if (occ[0] == 0) {
        int o0 = 1, o1 = 1;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o0, fvg::verify_gqa16<false, 4>, 128, smem4));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o1, fvg::verify_gqa16<true,  4>, 128, smem4));
        occ[0] = std::max(o0, 1);
        occ[1] = std::max(o1, 1);
    }
    const int ntiles = std::max(1, (n_kv + 7) / 8);
    const int nsplit = std::max(1, std::min((occ[kv_q8 ? 1 : 0] * nsm) / nkvh, ntiles));

    const size_t nslot = (size_t) n_tok * n_head * nsplit;
    ggml_cuda_pool_alloc<half>  split_o(ctx.pool(), nslot * fvg::D);
    ggml_cuda_pool_alloc<float> split_m(ctx.pool(), nslot);
    ggml_cuda_pool_alloc<float> split_l(ctx.pool(), nslot);

    const dim3 grid(nsplit, nkvh, (n_tok + 7) / 8);
    const int64_t nbm1 = mask->nb[1] / sizeof(half);

    // the K bounding-box sidecar (src[7], src[8]), only for whole-cache layers with boxes of the cache's size
    const ggml_tensor * box_min = dst->src[7];
    const ggml_tensor * box_max = dst->src[8];
    if (box_min && box_max && kv_count &&
            box_min->type == GGML_TYPE_F32 && box_max->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(box_min, box_max) && box_min->ne[1]*64 == n_kv && box_min->ne[0] == 2*fvg::D) {
        // ok
    } else {
        box_min = nullptr;
        box_max = nullptr;
    }
    const float * box_min_ptr = box_min ? (const float *) box_min->data : nullptr;
    const float * box_max_ptr = box_max ? (const float *) box_max->data : nullptr;
    const int   box_n_embd = box_min ? (int) box_min->ne[0] : 0;
    const int   box_min_kv = fvg_box_min_kv();
    const float box_thresh = fvg_box_thresh();

    static bool logged = false, logged_whole = false, logged_box = false;
    if (getenv("LLAMA_FVG_LOG") && (!logged || (!logged_whole && kv_count != nullptr) || (!logged_box && box_min_ptr != nullptr))) {
        if (box_min_ptr != nullptr) { logged_box = true; }
        else if (kv_count != nullptr) { logged_whole = true; } else { logged = true; }
        GGML_LOG_WARN("fvg: launch n_tok=%d n_head=%d nkvh=%d n_kv=%d nsplit=%d kv_q8=%d kv_count=%p box=%p\n",
                n_tok, n_head, nkvh, n_kv, nsplit, (int) kv_q8, (const void *) kv_count, (const void *) box_min_ptr);
    }

    if (kv_q8) {
        fvg::verify_gqa16<true, 4><<<grid, 128, smem4, stream>>>(
            (const float *) Q->data, (const char *) K->data, (const char *) V->data, (const half *) mask->data,
            split_o.get(), split_m.get(), split_l.get(), n_tok, n_head, nkvh,
            Q->nb[1], Q->nb[2], K->nb[1], K->nb[2], V->nb[1], V->nb[2], nbm1, n_kv,
            kv_count, nsplit, scale, box_min_ptr, box_max_ptr, box_n_embd, box_min_kv, box_thresh);
    } else {
        fvg::verify_gqa16<false, 4><<<grid, 128, smem4, stream>>>(
            (const float *) Q->data, (const char *) K->data, (const char *) V->data, (const half *) mask->data,
            split_o.get(), split_m.get(), split_l.get(), n_tok, n_head, nkvh,
            Q->nb[1], Q->nb[2], K->nb[1], K->nb[2], V->nb[1], V->nb[2], nbm1, n_kv,
            kv_count, nsplit, scale, box_min_ptr, box_max_ptr, box_n_embd, box_min_kv, box_thresh);
    }
    CUDA_CHECK(cudaGetLastError());
    fvg::merge_splits<<<n_tok * n_head, fvg::D, 0, stream>>>(
        split_o.get(), split_m.get(), split_l.get(), (float *) dst->data, nsplit);
    CUDA_CHECK(cudaGetLastError());
}


void ggml_cuda_flash_attn_ext_prefill_gqa16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    cudaStream_t stream = ctx.stream();
    const int n_tok  = (int) Q->ne[1];
    const int n_head = (int) Q->ne[2];
    const int nkvh   = (int) K->ne[2];
    const int n_kv   = (int) K->ne[1];
    const bool kv_q8 = K->type == GGML_TYPE_Q8_0;
    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    constexpr size_t smem8 = (size_t) (8 * 32 + 8) * fvg::SSTRIDE * sizeof(half2);
    CUDA_SET_SHARED_MEMORY_LIMIT((fvg::verify_gqa16<false, 8>), smem8);
    CUDA_SET_SHARED_MEMORY_LIMIT((fvg::verify_gqa16<true,  8>), smem8);

    const size_t nslot = (size_t) n_tok * n_head;
    ggml_cuda_pool_alloc<half>  split_o(ctx.pool(), nslot * fvg::D);
    ggml_cuda_pool_alloc<float> split_m(ctx.pool(), nslot);
    ggml_cuda_pool_alloc<float> split_l(ctx.pool(), nslot);
    const int64_t nbm1 = mask->nb[1] / sizeof(half);
    const dim3 grid(1, nkvh, (n_tok + 15) / 16);
    if (kv_q8) {
        fvg::verify_gqa16<true, 8><<<grid, 256, smem8, stream>>>(
            (const float *) Q->data, (const char *) K->data, (const char *) V->data, (const half *) mask->data,
            split_o.get(), split_m.get(), split_l.get(), n_tok, n_head, nkvh,
            Q->nb[1], Q->nb[2], K->nb[1], K->nb[2], V->nb[1], V->nb[2], nbm1, n_kv,
            nullptr, 1, scale, nullptr, nullptr, 0, 0, 0.0f);
    } else {
        fvg::verify_gqa16<false, 8><<<grid, 256, smem8, stream>>>(
            (const float *) Q->data, (const char *) K->data, (const char *) V->data, (const half *) mask->data,
            split_o.get(), split_m.get(), split_l.get(), n_tok, n_head, nkvh,
            Q->nb[1], Q->nb[2], K->nb[1], K->nb[2], V->nb[1], V->nb[2], nbm1, n_kv,
            nullptr, 1, scale, nullptr, nullptr, 0, 0, 0.0f);
    }
    CUDA_CHECK(cudaGetLastError());
    fvg::merge_splits<<<n_tok * n_head, fvg::D, 0, stream>>>(
        split_o.get(), split_m.get(), split_l.get(), (float *) dst->data, 1);
    CUDA_CHECK(cudaGetLastError());
}

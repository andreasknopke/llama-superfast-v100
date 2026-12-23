#pragma once

// Muse-Glimmer global-layer FMM-2 index arena layout (shared by the KV cache allocation, the graph, and the CUDA
// kernels). One arena per global (NoPE) layer, holding per-KV-head cluster statistics and 64-token exact pages.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define GGML_FMM2_HD __host__ __device__
#else
#define GGML_FMM2_HD
#endif

namespace fmm2 {

constexpr int kClusters   = 512;  // spherical clusters per KV head
constexpr int kPage       = 64;   // tokens per cluster page
constexpr int kSink       = 64;   // [0, kSink) always exact, never clustered
constexpr int kHeadDim    = 128;
constexpr int kKvHeads    = 2;
constexpr int kCtrlInts   = 8;

// control block fields (int32 at offset 0 of the arena)
constexpr int kCtrlNumPages0   = 0;
constexpr int kCtrlNumPages1   = 1;
constexpr int kCtrlMaxPages    = 2;
constexpr int kCtrlIndexedEnd  = 3;  // [64, indexed_end) is clustered
constexpr int kCtrlPos0        = 4;  // first position of the current ubatch
constexpr int kCtrlSeeded      = 5;

GGML_FMM2_HD inline constexpr size_t align256(size_t x) { return (x + 255) & ~size_t(255); }

GGML_FMM2_HD inline constexpr int64_t max_pages_for(int64_t kv_size) {
    return (kv_size + kPage - 1) / kPage + kClusters + 64;
}

struct layout_t {
    int64_t max_pages = 0;
    size_t ctrl = 0;
    size_t head0 = 0;
    size_t head_stride = 0;
    // per-head offsets relative to the arena base (for head 0; head h adds h * head_stride)
    size_t cent = 0;
    size_t mu = 0;
    size_t vmean = 0;
    size_t sum_k = 0;
    size_t sum_k2 = 0;
    size_t sum_v = 0;
    size_t count = 0;
    size_t log_count = 0;
    size_t trace = 0;
    size_t head_page = 0;
    size_t page_next = 0;
    size_t page_len = 0;
    size_t page_toks = 0;
    size_t page_mu = 0;
    size_t page_vmean = 0;
    size_t page_log_len = 0;
    size_t total = 0;
};

GGML_FMM2_HD inline layout_t make_layout(int64_t max_pages) {
    layout_t l;
    l.max_pages = max_pages;
    l.ctrl = 0;
    l.head0 = align256(size_t(kCtrlInts) * sizeof(int32_t));

    const size_t mp = size_t(max_pages);
    size_t off = 0;
#define FMM2_TAKE(field, bytes) do { l.field = off; off += align256(size_t(bytes)); } while (0)
    FMM2_TAKE(cent,         size_t(kClusters) * kHeadDim * 2);
    FMM2_TAKE(mu,           size_t(kClusters) * kHeadDim * 2);
    FMM2_TAKE(vmean,        size_t(kClusters) * kHeadDim * 2);
    FMM2_TAKE(sum_k,        size_t(kClusters) * kHeadDim * 4);
    FMM2_TAKE(sum_k2,       size_t(kClusters) * kHeadDim * 4);
    FMM2_TAKE(sum_v,        size_t(kClusters) * kHeadDim * 4);
    FMM2_TAKE(count,        size_t(kClusters) * 4);
    FMM2_TAKE(log_count,    size_t(kClusters) * 4);
    FMM2_TAKE(trace,        size_t(kClusters) * 4);
    FMM2_TAKE(head_page,    size_t(kClusters) * 4);
    FMM2_TAKE(page_next,    mp * 4);
    FMM2_TAKE(page_len,     mp * 4);
    FMM2_TAKE(page_toks,    mp * kPage * 4);
    FMM2_TAKE(page_mu,      mp * kHeadDim * 2);
    FMM2_TAKE(page_vmean,   mp * kHeadDim * 2);
    FMM2_TAKE(page_log_len, mp * 4);
#undef FMM2_TAKE
    l.head_stride = off;

    const size_t base = l.head0;
    l.cent += base; l.mu += base; l.vmean += base; l.sum_k += base; l.sum_k2 += base; l.sum_v += base;
    l.count += base; l.log_count += base; l.trace += base; l.head_page += base; l.page_next += base;
    l.page_len += base; l.page_toks += base; l.page_mu += base; l.page_vmean += base; l.page_log_len += base;
    l.total = base + off * size_t(kKvHeads);
    return l;
}

GGML_FMM2_HD inline layout_t make_layout_kv(int64_t kv_size) {
    return make_layout(max_pages_for(kv_size));
}

inline size_t arena_bytes(int64_t kv_size) {
    return make_layout_kv(kv_size).total;
}

#undef GGML_FMM2_HD

} // namespace fmm2

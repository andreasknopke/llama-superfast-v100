#include "common.cuh"

// GGML_OP_KV_BOX_UPDATE: in-place update of the per-64-cell K bounding boxes (Muse-Glimmer exact interval-box pruning)
void ggml_cuda_op_kv_box_update(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

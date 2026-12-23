#include "volta-cutlass-gemm.cuh"

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/half.h"

#include <cstdint>

// Interleaved gate/up rows in the weight, FP16 accumulators, FP32 result viewed as pairs of uint16 columns:
// each fragment of 8 half accumulators is 4 (gate, up) pairs -> 4 floats = 8 uint16_t, which is one 128-bit access.
template <int kPow2Shift>
struct InterleavedSwiGluF32OutEpilogue {
    using ElementOutput      = std::uint16_t;
    using ElementAccumulator = cutlass::half_t;
    using ElementCompute     = cutlass::half_t;
    using ElementSource      = std::uint16_t;
    static int const kCount  = 8;
    static bool const kIsHeavy = false;

    using FragmentOutput      = cutlass::Array<std::uint16_t, kCount>;
    using FragmentAccumulator = cutlass::Array<cutlass::half_t, kCount>;
    using FragmentSource      = cutlass::Array<std::uint16_t, kCount>;
    using ComputeFragment     = cutlass::Array<cutlass::half_t, kCount>;

    struct Params {
        CUTLASS_HOST_DEVICE Params() {}
    };

    CUTLASS_HOST_DEVICE InterleavedSwiGluF32OutEpilogue(Params const&) {}
    CUTLASS_HOST_DEVICE bool is_source_needed() const { return false; }
    CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}

    CUTLASS_DEVICE FragmentOutput operator()(FragmentAccumulator const& acc) const {
        FragmentOutput out;
        auto* f = reinterpret_cast<float *>(&out);
        constexpr float kMul = (kPow2Shift == 0) ? 1.0f : (1.0f / static_cast<float>(1 << kPow2Shift));
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kCount / 2; ++i) {
            const float g = float(acc[2*i]);
            const float u = float(acc[2*i + 1]);
            f[i] = __fdividef(g, 1.0f + __expf(-g)) * u * kMul;
        }
        return out;
    }

    CUTLASS_DEVICE FragmentOutput operator()(FragmentAccumulator const& acc, FragmentSource const&) const {
        return (*this)(acc);
    }
};
static_assert(sizeof(InterleavedSwiGluF32OutEpilogue<0>::FragmentOutput) == 4 * sizeof(float));

using VoltaGemmSwiGluF32Out_256x128 = cutlass::gemm::device::Gemm<
    cutlass::half_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::layout::ColumnMajor,
    std::uint16_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm70,
    cutlass::gemm::GemmShape<256, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<8, 8, 4>,
    InterleavedSwiGluF32OutEpilogue<0>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, 2>;

using VoltaGemmF16Acc_256x128 = cutlass::gemm::device::Gemm<
    cutlass::half_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::layout::ColumnMajor,
    cutlass::half_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm70,
    cutlass::gemm::GemmShape<256, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<8, 8, 4>,
    cutlass::epilogue::thread::LinearCombination<cutlass::half_t, 8, cutlass::half_t, cutlass::half_t>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, 2>;

bool ggml_cuda_volta_cutlass_gemm_f16acc(const half * x_f16, const half * w_f16, half * out_f16,
        int m, int n, int k, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0 || (k % 8) != 0 || (n % 8) != 0) {
        return false;
    }
    cutlass::gemm::GemmCoord problem(m, n, k);
    VoltaGemmF16Acc_256x128 gemm_op;
    const cutlass::half_t alpha(1.0f);
    const cutlass::half_t beta(0.0f);
    typename VoltaGemmF16Acc_256x128::Arguments args{
        problem,
        {reinterpret_cast<const cutlass::half_t *>(x_f16), k},
        {reinterpret_cast<const cutlass::half_t *>(w_f16), k},
        {reinterpret_cast<cutlass::half_t *>(out_f16), n},
        {reinterpret_cast<cutlass::half_t *>(out_f16), n},
        {alpha, beta},
        1};
    if (gemm_op.can_implement(args) != cutlass::Status::kSuccess) {
        return false;
    }
    if (gemm_op.initialize(args, nullptr, stream) != cutlass::Status::kSuccess) {
        return false;
    }
    if (gemm_op(stream) != cutlass::Status::kSuccess) {
        return false;
    }
    return true;
}

bool ggml_cuda_volta_cutlass_swiglu_f16acc_pair(const half * x_f16, const half * w_interleaved_f16,
        float * out_f32, int m, int inter, int k, cudaStream_t stream) {
    if (m <= 0 || inter <= 0 || k <= 0 || (k % 8) != 0 || (inter % 8) != 0) {
        return false;
    }
    const int n = 2*inter;
    cutlass::gemm::GemmCoord problem(m, n, k);
    VoltaGemmSwiGluF32Out_256x128 gemm_op;
    auto * out_u16 = reinterpret_cast<std::uint16_t *>(out_f32);
    const int ldc = 2*inter;
    typename VoltaGemmSwiGluF32Out_256x128::Arguments args{
        problem,
        {reinterpret_cast<const cutlass::half_t *>(x_f16), k},
        {reinterpret_cast<const cutlass::half_t *>(w_interleaved_f16), k},
        {out_u16, ldc},
        {out_u16, ldc},
        {},
        1};
    if (gemm_op.can_implement(args) != cutlass::Status::kSuccess) {
        return false;
    }
    if (gemm_op.initialize(args, nullptr, stream) != cutlass::Status::kSuccess) {
        return false;
    }
    if (gemm_op(stream) != cutlass::Status::kSuccess) {
        return false;
    }
    return true;
}

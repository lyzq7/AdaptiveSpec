#pragma once
// Handbook 第 87 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/87
// 此文件只由锁定版本的 ggml HIP 翻译单元包含，使用其 block_q8_0 格式与 stream。
// 第 60–63、83、87、130、131 讲。W:[N,D] 每 32 个 int8 共享一个 FP16 scale，
// X:[M,D] 为 FP32，输出 [M,N]。一个 wave32 对应一行 W，同时服务 Tile 个 token。
// 权重只读一次，在寄存器内反量化并乘加，省去写出 FP32 整矩阵和量化激活的误差。
// 与按 M 切换 GEMV/GEMM 的区别是各 lane 的 D 分片和横向归约顺序恒定。
// 输入输出内存与 stream 归 ggml 持有。启动异步，不在这里同步或操作别的 stream。
// 测试见 scripts/test.sh hip 和 experiments/parity.py。ASPEC_HIP_NATIVE=1 复测原算子。
#include "attention.cuh"
#include <cstdio>
#include <cstdlib>

template <int Tile>
static __global__ void aspec_q8_matmul(const block_q8_0* __restrict__ w, const float* __restrict__ x,
                                       float* __restrict__ out, int n, int d, int m, int ldx, int ldy) {
    const int lane = threadIdx.x;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int first = blockIdx.y * Tile;
    if (row >= n)
        return;
    const auto* blocks = w + static_cast<size_t>(row) * (d / 32);
    float sums[Tile] = {};
    // 每个 wave 每步读四个 Q8 块，每 lane 连续读取 4 个通道。
    for (int col = lane * 4; col < d; col += 128) {
        const auto& block = blocks[col >> 5];
        const int k = col & 31;
        const float scale = __half2float(block.d);
        const float a = scale * block.qs[k], b = scale * block.qs[k + 1];
        const float c = scale * block.qs[k + 2], e = scale * block.qs[k + 3];
#pragma unroll
        for (int j = 0; j < Tile; ++j) {
            if (first + j < m) {
                const auto* src = x + (first + j) * ldx + col;
                float s = sums[j];
                s = fmaf(a, src[0], s);
                s = fmaf(b, src[1], s);
                s = fmaf(c, src[2], s);
                sums[j] = fmaf(e, src[3], s);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < Tile; ++j) {
        float s = sums[j];
#pragma unroll
        for (int skip = 16; skip > 0; skip /= 2)
            s += __shfl_down(s, skip, 32);
        if (lane == 0 && first + j < m)
            out[(first + j) * ldy + row] = s;
    }
}

#ifndef ASPEC_STANDALONE
static bool aspec_hip_matmul(ggml_backend_cuda_context& ctx, const ggml_tensor* w, const ggml_tensor* x,
                             ggml_tensor* y) {
    static const bool native = std::getenv("ASPEC_HIP_NATIVE") != nullptr;
    if (native || ggml_cuda_info().devices[ctx.device].warp_size != 32)
        return false;
    static const bool debug = std::getenv("ASPEC_HIP_SHAPES") != nullptr;
    if (debug && std::strstr(y->name, "-0") != nullptr) {
        std::fprintf(stderr,
                     "aspec_mm %s %s [%ld,%ld,%ld,%ld] %s [%ld,%ld,%ld,%ld] -> %s [%ld,%ld,%ld,%ld]\n",
                     y->name, ggml_type_name(w->type), w->ne[0], w->ne[1], w->ne[2], w->ne[3],
                     ggml_type_name(x->type), x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                     ggml_type_name(y->type), y->ne[0], y->ne[1], y->ne[2], y->ne[3]);
    }
    if (aspec_attention(ctx, w, x, y))
        return true;
    if (w->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
        w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || x->ne[1] > 256 ||
        !ggml_is_contiguous(w) || x->nb[0] != sizeof(float) || y->nb[0] != sizeof(float) ||
        x->nb[1] % 4 || y->nb[1] % 4 || w->ne[0] % 32 || w->ne[0] > 1048576 || w->ne[1] > 1048576 ||
        x->nb[1] > (1u << 24) || y->nb[1] > (1u << 24) || ggml_get_src_scale(y, 0))
        return false;
    int n = w->ne[1], d = w->ne[0], m = x->ne[1];
    auto launch = [&](auto tile) {
        constexpr int T = decltype(tile)::value;
        aspec_q8_matmul<T><<<dim3((n + 3) / 4, (m + T - 1) / T), dim3(32, 4), 0, ctx.stream()>>>(
            static_cast<const block_q8_0*>(w->data), static_cast<const float*>(x->data),
            static_cast<float*>(y->data), n, d, m, x->nb[1] / 4, y->nb[1] / 4);
    };
    if (m == 1)
        launch(std::integral_constant<int, 1>{});
    else if (m <= 3)
        launch(std::integral_constant<int, 3>{});
    else if (m <= 5)
        launch(std::integral_constant<int, 5>{});
    else
        launch(std::integral_constant<int, 9>{});
    return true;
}
#endif

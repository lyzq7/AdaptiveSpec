#pragma once
// Handbook 第 83 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/83
// 第 27、83、85 讲。融合缩放、加性掩码与归一化，掩码来自真实 sequence 关系。
// logits 和输出 [H,M,S]，mask [M,S] 广播到每个查询头。每个 wave 处理一行。
// 不对齐到位置 0 的行也必须给出相同的概率，分母使用 FP64 再转成 FP32。
// 本核专用于无 ALiBi、无 attention sink 的单流 GQA 图。越界场景交还上游。
// 运行 scripts/hip-test.sh 校验掩码、概率和与 FP64 数值，logit_probe 校验整模型。
#include <cstdlib>
template <class Mask>
static __global__ void aspec_masked(const float* input, const Mask* bias, float* output, int cols,
                                    int queries, int pitch, float scale) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const int base = row * cols;
    const auto* mask = bias + (row % queries) * pitch;
    float maximum = -__builtin_inff();
    for (int j = lane; j < cols; j += 32)
        maximum = fmaxf(maximum, fmaf(input[base + j], scale, float(mask[j])));
#pragma unroll
    for (int bit = 16; bit; bit /= 2)
        maximum = fmaxf(maximum, __shfl_xor(maximum, bit, 32));
    double sum = 0;
    for (int j = lane; j < cols; j += 32) {
        const float e = expf(fmaf(input[base + j], scale, float(mask[j])) - maximum);
        output[base + j] = e;
        sum += e;
    }
#pragma unroll
    for (int bit = 16; bit; bit /= 2)
        sum += __shfl_xor(sum, bit, 32);
    const auto inv = static_cast<float>(1.0 / sum);
    for (int j = lane; j < cols; j += 32)
        output[base + j] *= inv;
}
#ifndef ASPEC_STANDALONE
static bool aspec_try_masked(ggml_backend_cuda_context& ctx, ggml_tensor* out, float scale,
                             float max_bias) {
    static const bool skip = std::getenv("ASPEC_HIP_NATIVE") || std::getenv("ASPEC_HIP_Q8_ONLY") ||
                             std::getenv("ASPEC_HIP_NATIVE_SUM");
    auto* x = out->src[0];
    auto* mask = out->src[1];
    if (skip || ggml_cuda_info().devices[ctx.device].warp_size != 32 || !mask || out->src[2] ||
        max_bias != 0.f || x->ne[3] != 1 || x->ne[2] < 2 || x->ne[2] > 512 || x->ne[0] > 4096 ||
        x->ne[1] > 256 || mask->ne[0] != x->ne[0] || mask->ne[1] < x->ne[1] || mask->ne[2] != 1 ||
        mask->ne[3] != 1 || !ggml_is_contiguous(x) || !ggml_is_contiguous(out) ||
        (mask->type != GGML_TYPE_F32 && mask->type != GGML_TYPE_F16) ||
        mask->nb[0] != ggml_type_size(mask->type) || mask->nb[1] > (1u << 22))
        return false;
    auto launch = [&](auto* bias) {
        aspec_masked<<<ggml_nrows(x), 32, 0, ctx.stream()>>>(
            static_cast<const float*>(x->data), bias, static_cast<float*>(out->data), x->ne[0],
            x->ne[1], mask->nb[1] / sizeof(*bias), scale);
    };
    if (mask->type == GGML_TYPE_F32)
        launch(static_cast<const float*>(mask->data));
    else
        launch(static_cast<const __half*>(mask->data));
    return true;
}
#endif

#pragma once
// Handbook 第 85 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/85
// 第 27、39、69、85 讲。QK 与 PV 是相同的分组点积，索引按 ggml 的维度顺序。
// K:[Dh,S,Hkv] × Q:[Dh,M,Hq] → [S,M,Hq]，经 scale + mask + softmax 后，
// Vᵀ:[S,Dh,Hkv] × P:[S,M,Hq] → [Dh,M,Hq]。S 是含对齐的实际 KV 长度。
// Hq/Hkv 个查询头共享一个 KV 头。mask 仍在原图，不能在此把物理行当作因果位置。
// 非融合参考内核，意在消除不同 M 的半精度累加分歧；不声称实现 FlashAttention。
struct AspecTensor {
    char* ptr;
    size_t b0, b1, b2;
    __device__ const char* at(int i, int j, int h) const { return ptr + i * b0 + j * b1 + h * b2; }
};
template <class Acc>
static __global__ void aspec_attention_dot(AspecTensor w, AspecTensor x, AspecTensor y, int d, int n,
                                           int ratio) {
    const int lane = threadIdx.x;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int token = blockIdx.y;
    const int head = blockIdx.z;
    if (row >= n)
        return;
    Acc sum = 0;
    // 一个 wave 只处理一个点积。每次处理 32 个通道，并行方式与本轮 M 无关。
    for (int col = lane; col < d; col += 32) {
        const auto a = __half2float(*reinterpret_cast<const __half*>(w.at(col, row, head / ratio)));
        const auto b = *reinterpret_cast<const float*>(x.at(col, token, head));
        sum += Acc(a) * Acc(b);
    }
#pragma unroll
    for (int skip = 16; skip; skip /= 2)
        sum += __shfl_down(sum, skip, 32);
    if (!lane)
        *reinterpret_cast<float*>(y.ptr + row * y.b0 + token * y.b1 + head * y.b2) = sum;
}

#ifndef ASPEC_STANDALONE
static bool aspec_attention(ggml_backend_cuda_context& ctx, const ggml_tensor* w, const ggml_tensor* x,
                            ggml_tensor* y) {
    static const bool skip = std::getenv("ASPEC_HIP_Q8_ONLY") != nullptr;
    if (skip || w->type != GGML_TYPE_F16 || x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
        w->ne[3] != 1 || x->ne[3] != 1 || x->ne[2] < 2 || x->ne[2] > 512 || x->ne[2] % w->ne[2] ||
        x->ne[1] > 256 || w->ne[0] > 131072 || w->ne[1] > 131072 ||
        (std::strncmp(y->name, "kq-", 3) && std::strncmp(y->name, "kqv-", 4)))
        return false;
    auto info = [](const ggml_tensor* t) {
        return AspecTensor{static_cast<char*>(t->data), t->nb[0], t->nb[1], t->nb[2]};
    };
    auto grid = dim3((w->ne[1] + 3) / 4, x->ne[1], x->ne[2]);
    // QK 在 head_dim 上归约；仅 PV 跨越可能含空槽和旁支的 KV 轴。
    static const bool fast = std::getenv("ASPEC_HIP_NATIVE_DOT") != nullptr;
    if (!fast && !std::strncmp(y->name, "kqv-", 4))
        aspec_attention_dot<double><<<grid, dim3(32, 4), 0, ctx.stream()>>>(
            info(w), info(x), info(y), w->ne[0], w->ne[1], x->ne[2] / w->ne[2]);
    else
        aspec_attention_dot<float><<<grid, dim3(32, 4), 0, ctx.stream()>>>(
            info(w), info(x), info(y), w->ne[0], w->ne[1], x->ne[2] / w->ne[2]);
    return true;
}
#endif

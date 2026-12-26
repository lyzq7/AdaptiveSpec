#pragma once
// 第 61、73、86 讲 https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/73
// [R,V] 的每行只写一个 int32。一个 block 归约一行，单流由 ggml 排序。
// 并列按较小词表 ID 取胜。例如 logits[31]==logits[32]，只比较分数可能选中 lane 0 的 32。
// 每行 O(V)，线程寄存器与每块 32 对共享内存由设备分配。测试见 scripts/hip-test.sh。
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct AspecBest {
    float score;
    int id;
    __device__ void add(float v, int i) {
        if (v > score || (v == score && i < id)) {
            score = v;
            id = i;
        }
    }
    __device__ void reduce() {
        for (int k = 16; k > 0; k /= 2) {
            float v = __shfl_xor(score, k, 32);
            int i = __shfl_xor(id, k, 32);
            add(v, i);
        }
    }
};
static __global__ void aspec_top1(const float* __restrict__ scores, int32_t* __restrict__ ids, int n) {
    __shared__ AspecBest waves[32];
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const float* row = scores + size_t(blockIdx.x) * n;
    AspecBest best{-INFINITY, INT32_MAX};
    for (int i = tid; i < n; i += blockDim.x) {
        float x = row[i];
        // 把任意 NaN 传播到全局最大值。最大值非有限时整行返回错误标志。
        best.add(isnan(x) ? INFINITY : x, i);
    }
    best.reduce();
    if (!lane)
        waves[tid / 32] = best;
    __syncthreads();
    if (tid < 32) {
        best = lane < int(blockDim.x) / 32 ? waves[lane] : AspecBest{-INFINITY, INT32_MAX};
        best.reduce();
        if (!tid)
            ids[blockIdx.x] = isfinite(best.score) ? best.id : -1;
    }
}

#ifndef ASPEC_STANDALONE
static bool aspec_select_top1(ggml_backend_cuda_context& ctx, ggml_tensor* dst) {
    if (std::strcmp(dst->name, "aspec_top1") != 0)
        return false;
    const auto* src = dst->src[0];
    GGML_ASSERT(src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32 && ggml_is_contiguous(src));
    GGML_ASSERT(src->ne[0] > 0 && src->ne[0] < INT32_MAX - 1024);
    static const bool verbose = [] {
        if (std::getenv("ASPEC_LLAMA_VERBOSE"))
            std::fputs("AdaptiveSpec: HIP top1 kernel selected\n", stderr);
        return true;
    }();
    (void)verbose;
    aspec_top1<<<ggml_nrows(src), 1024, 0, ctx.stream()>>>(
        static_cast<const float*>(src->data), static_cast<int32_t*>(dst->data), src->ne[0]);
    return true;
}
#endif

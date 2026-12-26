#pragma once
// Handbook 第 69 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/69
// 仅在锁定的 ggml/vec.cpp 中编译，输入由原调用者持有。第 27、69、75、126 讲。
// 独立序列占用同一个物理 KV 空间时，padding 的 0 会把非零项移到不同 SIMD lane。
// FP32 归约的微小差别经后续 Q8 激活量化可跳到不同量化格。这里把归一化分母和
// P×V 的累加升为 FP64，输出依旧 FP32，不改变权重和 KV 格式。时间 O(S)，空间 O(1)。
// 通过 ASPEC_SHIFT_ONLY=1 build/release/logit_probe 对照物理起点偏移 1/5/16/32/67。
#include <cstdlib>
namespace {
inline bool aspec_native_dot() {
    static const bool skip = std::getenv("ASPEC_CPU_NATIVE") || std::getenv("ASPEC_CPU_NATIVE_DOT");
    return skip;
}
inline bool aspec_native_sum() {
    static const bool skip = std::getenv("ASPEC_CPU_NATIVE") || std::getenv("ASPEC_CPU_NATIVE_SUM");
    return skip;
}
#if defined(__AVX2__) && defined(__F16C__)
inline double aspec_reduce(__m256d x) {
    const auto pair = _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
    return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
}
#endif
// 对非 flash 注意力，x 是某一 V 通道跨 S 个位置的 FP16，y 是遮罩后的一行 FP32 概率。
inline float aspec_dot(const ggml_fp16_t* x, const float* y, int n) {
    int i = 0;
    double total = 0;
#if defined(__AVX2__) && defined(__F16C__)
    __m256d even = _mm256_setzero_pd(), odd = _mm256_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        auto v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i)));
        auto lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
        auto hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
        even = _mm256_add_pd(even, _mm256_mul_pd(lo, _mm256_cvtps_pd(_mm_loadu_ps(y + i))));
        odd = _mm256_add_pd(odd, _mm256_mul_pd(hi, _mm256_cvtps_pd(_mm_loadu_ps(y + i + 4))));
    }
    total = aspec_reduce(_mm256_add_pd(even, odd));
#endif
    for (; i < n; i++)
        total += double(GGML_CPU_FP16_TO_FP32(x[i])) * y[i];
    return static_cast<float>(total);
}
inline double aspec_denominator(const float* values, int n) {
    double total = 0;
    int i = 0;
#if defined(__AVX2__) && defined(__F16C__)
    auto sum = _mm256_setzero_pd();
    for (; i + 4 <= n; i += 4)
        sum = _mm256_add_pd(sum, _mm256_cvtps_pd(_mm_loadu_ps(values + i)));
    total = aspec_reduce(sum);
#endif
    for (; i < n; ++i)
        total += values[i];
    return total;
}
} // namespace

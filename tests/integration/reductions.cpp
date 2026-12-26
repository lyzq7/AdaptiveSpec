// 直接测试用于 ggml 的归约头。转换由锁定的 ggml-base 完成，参考值使用 long double。
// 真实模型是否实际命中这些计算形状，另由 logit_probe 的物理偏移差分覆盖。
#include <algorithm>
#include <cmath>
#include <ggml.h>
#include <gtest/gtest.h>
#if defined(__AVX2__) && defined(__F16C__)
#include <immintrin.h>
#endif
#include <random>
#include <vector>
#define GGML_CPU_FP16_TO_FP32(x) ggml_fp16_to_fp32(x)
#include "../../src/backend/stable_reduction.hpp"
#undef GGML_CPU_FP16_TO_FP32

TEST(Reduction, NumericAndPadding) {
    EXPECT_EQ(aspec_native_dot(),
              std::getenv("ASPEC_CPU_NATIVE") || std::getenv("ASPEC_CPU_NATIVE_DOT"));
    EXPECT_EQ(aspec_native_sum(),
              std::getenv("ASPEC_CPU_NATIVE") || std::getenv("ASPEC_CPU_NATIVE_SUM"));
    std::mt19937 rng(774);
    for (int n : {1, 7, 8, 9, 63, 128, 129, 251, 512, 4096, 8193}) {
        std::vector<ggml_fp16_t> values(n);
        std::vector<float> probs(n);
        long double dot = 0, sum = 0;
        for (int i = 0; i < n; ++i) {
            values[i] = ggml_fp32_to_fp16(float(int(rng() % 257) - 128) / 16.f);
            probs[i] = float(rng() % 65536) / 65536.f;
            dot += static_cast<long double>(ggml_fp16_to_fp32(values[i])) * probs[i];
            sum += probs[i];
        }
        for (int offset : {0, 1, 5, 16, 67}) {
            std::vector<ggml_fp16_t> x(n + offset, ggml_fp32_to_fp16(1.f));
            std::vector<float> y(n + offset, 0.f);
            std::copy(values.begin(), values.end(), x.begin() + offset);
            std::copy(probs.begin(), probs.end(), y.begin() + offset);
            EXPECT_EQ(aspec_dot(x.data(), y.data(), n + offset), static_cast<float>(dot));
            EXPECT_EQ(aspec_denominator(y.data(), n + offset), static_cast<double>(sum));
        }
    }
}

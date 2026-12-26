// 一行分数只需返回一个最优 ID。标量与 SIMD 共用相同的并列和错误约定，可并行只读不同输入。
// Handbook 第 73 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/73
// 验证　build/debug/unit_tests --gtest_filter=Greedy.RandomTailAndTies
#include "adaptivespec/backend.hpp"
#include <cmath>
#include <cstdlib>
#include <limits>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ASPEC_HAS_TARGET_AVX2
#endif
namespace aspec {
namespace {
void check_count(size_t n) {
    if (!n || n > static_cast<size_t>(std::numeric_limits<Token>::max()))
        throw std::invalid_argument("logit count");
}
constexpr float neg_inf = -std::numeric_limits<float>::infinity();
struct Best {
    float value = neg_inf;
    Token id = -1;
    void visit(float score, Token at) {
        if (std::isnan(score))
            throw std::runtime_error("NaN logit");
        if (score > value || (score == value && at < id)) {
            value = score;
            id = at;
        }
    }
    Token finish() const {
        if (!std::isfinite(value))
            throw std::runtime_error("no finite argmax");
        return id;
    }
};
#ifdef ASPEC_HAS_TARGET_AVX2
// 第 33、62、73、83、131 讲。连续扫描一行 FP32 logits [V]，无中间概率数组。
// 16 个独立归约解除长依赖链。每条 lane 只在严格更大时替换，最终横向合并还需比较 ID。
// 如 7 与 8 并列，一味取低 lane 会误选 8，导致一次错误贯穿整个自回归序列。
// 只使用局部寄存器与栈空间 O(1)，调用者拥有输入，在下一次前向之前完成读取。
__attribute__((target("avx2"))) Token avx2(std::span<const float> scores) {
    const auto init = _mm256_set1_ps(neg_inf);
    __m256 maxima[2]{init, init};
    __m256i where[2]{_mm256_set1_epi32(-1), _mm256_set1_epi32(-1)};
    __m256 bad = _mm256_setzero_ps();
    auto index = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    size_t i = 0;
    for (; i + 16 <= scores.size(); i += 16) {
        for (int j = 0; j < 2; ++j) {
            const auto x = _mm256_loadu_ps(scores.data() + i + j * 8);
            const auto gt = _mm256_cmp_ps(x, maxima[j], _CMP_GT_OQ);
            bad = _mm256_or_ps(bad, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
            where[j] = _mm256_castps_si256(
                _mm256_blendv_ps(_mm256_castsi256_ps(where[j]), _mm256_castsi256_ps(index), gt));
            maxima[j] = _mm256_max_ps(x, maxima[j]);
            index = _mm256_add_epi32(index, _mm256_set1_epi32(8));
        }
    }
    if (_mm256_movemask_ps(bad))
        throw std::runtime_error("NaN logit");
    Best best;
    for (int j = 0; j < 2; ++j) {
        alignas(32) float values[8];
        alignas(32) Token ids[8];
        _mm256_store_ps(values, maxima[j]);
        _mm256_store_si256(reinterpret_cast<__m256i*>(ids), where[j]);
        for (int k = 0; k < 8; ++k)
            best.visit(values[k], ids[k]);
    }
    for (; i < scores.size(); ++i)
        best.visit(scores[i], static_cast<Token>(i));
    return best.finish();
}
#endif
} // namespace

Token greedy_scalar(std::span<const float> scores) {
    // argmax(softmax(x)) = argmax(x)。允许被掩码的 -inf，拒绝 NaN、+inf 和全掩码行。
    check_count(scores.size());
    float value = neg_inf;
    Token id = -1;
    for (size_t i = 0; i < scores.size(); ++i) {
        if (std::isnan(scores[i]))
            throw std::runtime_error("NaN logit");
        if (scores[i] > value) {
            value = scores[i];
            id = static_cast<Token>(i);
        }
    }
    if (!std::isfinite(value))
        throw std::runtime_error("no finite argmax");
    return id;
}
bool use_simd() {
#ifdef ASPEC_HAS_TARGET_AVX2
    static const bool enabled = __builtin_cpu_supports("avx2") && !std::getenv("ASPEC_SCALAR");
    return enabled;
#else
    return false;
#endif
}
Token greedy(std::span<const float> scores) {
#ifdef ASPEC_HAS_TARGET_AVX2
    if (scores.size() >= 32 && use_simd()) {
        check_count(scores.size());
        return avx2(scores);
    }
#endif
    return greedy_scalar(scores);
}
} // namespace aspec

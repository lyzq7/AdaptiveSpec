// 把 K+1 个目标预测、K 个草稿与剩余预算变成唯一的可提交前缀。span 只借用，不改写共享状态。
// Handbook 第 96 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96
// 验证　build/debug/unit_tests --gtest_filter=Verify.ShiftAndBudget
#include "adaptivespec/verify.hpp"
#include <algorithm>

namespace aspec {
// Handbook 27、96、130。d=[7,8,9]，target 输入 [pending,7,8,9]，若输出
// p=[7,3,9,5]，则 p[0] 认可 7、p[1] 否定 8。p[2] 即使等于 9 也必须丢弃，
// 因为它看过错误的 8。返回 {1,3,true}，既不再算一次 3，也不提前写它的 KV。
// 全部相等时 p[k] 是 bonus。仅比较整数，不计算 softmax；时间 O(k)，额外空间 O(1)。
Verdict verify(const Backend& b, View d, View p, size_t room) {
    if (p.size() != d.size() + 1 || room == 0)
        throw std::invalid_argument("verification shape or budget");
    size_t i = 0;
    while (i < d.size() && i < room) {
        if (p[i] != d[i])
            return {i, p[i], true};
        if (b.eog(d[i]))
            return {i + 1, std::nullopt, false};
        ++i;
    }
    if (i == room)
        return {i, std::nullopt, false};
    return {i, p[i], false};
}
} // namespace aspec

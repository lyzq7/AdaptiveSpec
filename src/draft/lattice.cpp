// 输入借用行步长为 stride 的条件分数表，输出自己持有最多 W 条候选，额外空间 O(WK)。
// 局部计算无共享状态。第 97 讲只解释树验证背景，分差优先分叉是本项目使用的启发式。
// Handbook 第 97 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/97
// 验证　build/debug/unit_tests --gtest_filter=Lattice.ConditionalAndAlternatives
#include "adaptivespec/learned.hpp"
#include <algorithm>
#include <cmath>
namespace aspec {
// DFlash2 的候选 ID 与转移矩阵由第三方图产生。本函数自行做贪心索引和多路径构造。
// 先沿优势最大的边走，再在贪心路径分数差最小的位置各换一次次优边，后继按新
// predecessor 重新选择；不能只换 ID 而沿用旧的转移。O(W K C + K log K)，不采样。
Choices walk_lattice(std::span<const float> lattice, int stride, int top, int k, int width, int vocab) {
    if (top < 2 || top > 512 || stride < top + top * top || k < 1 || k > 64 || width < 1 ||
        width > 16 || lattice.size() < static_cast<size_t>(stride) * (k + 1))
        throw std::invalid_argument("bad lattice shape");
    std::vector<std::pair<float, int>> gaps;
    auto path = [&](int fork) {
        int prev = 0;
        Candidate out;
        for (int i = 1; i <= k; i++) {
            auto row = lattice.subspan(size_t(i) * stride, stride);
            auto scores = row.subspan(top + prev * top, top);
            int winner = greedy(scores);
            int alt = winner == 0 ? 1 : 0;
            for (int j = 0; j < top; j++)
                if (j != winner && scores[j] > scores[alt])
                    alt = j;
            if (fork < 0 && std::isfinite(scores[alt]))
                gaps.emplace_back(scores[winner] - scores[alt], i);
            prev = i == fork ? alt : winner;
            float id = row[prev];
            if (!(id >= 0 && static_cast<double>(id) < vocab && std::trunc(id) == id))
                throw std::runtime_error("invalid selector id");
            out.ids.push_back(static_cast<Token>(id));
        }
        return out;
    };
    Choices out{path(-1)};
    std::ranges::sort(gaps);
    for (auto [gap, i] : gaps) {
        if (out.size() >= static_cast<size_t>(width))
            break;
        auto other = path(i);
        if (std::ranges::find(out, other) == out.end())
            out.push_back(std::move(other));
    }
    return out;
}
} // namespace aspec

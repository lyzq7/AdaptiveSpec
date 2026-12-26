// 每轮临时拥有 trie 行表和叶路径。单写者验证完成后只保留赢家，再交由 KVCache 结算其拒绝尾部。
// W 条路径各至多 K 个候选，提取路径并判定 O(WK)，临时预测向量 O(K)，实际前向另计。
// Handbook 第 97 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/97
// 验证　build/debug/unit_tests --gtest_filter=Tree.TrieAndLongest
#include "adaptivespec/tree.hpp"
#include <algorithm>
#include <map>
namespace aspec {
TokenTree::TokenTree(Token pending, int past, const Choices& paths_in) {
    if (paths_in.empty() || paths_in.size() > 16 || past < 0 || past >= 131072)
        throw std::invalid_argument("invalid tree");
    rows.push_back({pending, past, 0});
    // W 条路径，每条最多 K 个 token。以 (父行,token) 为键构建 O(WK log(WK))
    // 的小型前缀树，空间 O(WK)。祖先 mask 是所有后代叶子位的并集。
    std::map<std::pair<size_t, Token>, size_t> edges;
    for (const auto& branch : paths_in) {
        if (branch.ids.empty() || branch.ids.size() > 64)
            throw std::invalid_argument("empty or long branch");
        uint32_t bit = 1u << paths.size();
        auto& path = paths.emplace_back();
        path.push_back(0);
        rows[0].mask |= bit;
        for (Token t : branch.ids) {
            auto [it, created] = edges.try_emplace({path.back(), t}, rows.size());
            if (created)
                rows.push_back({t, past + static_cast<int>(path.size()), 0});
            path.push_back(it->second);
            rows[path.back()].mask |= bit;
        }
    }
}
Tokens evaluate_tree(Backend& b, const TokenTree& tree, const Control& ctl) {
    const auto cap = b.limits();
    if (tree.paths.size() > static_cast<size_t>(cap.sequences) ||
        tree.rows.size() > static_cast<size_t>(cap.batch) ||
        tree.rows.size() > static_cast<size_t>(cap.context - b.past()))
        throw std::length_error("insufficient tree slots");
    // 只为已提交历史增加路径所有权；共享 KV 而非重复 prefill。后端禁止先分叉
    // 再合流，故同一位置的兄弟使用互斥的 ID 集合，注意力看不到对方。
    try {
        for (size_t s = 1; s < tree.paths.size(); ++s)
            b.copy(0, static_cast<int>(s));
        return b.run(tree.rows, ctl);
    } catch (...) {
        b.clear();
        throw;
    }
}
TreeChoice select_branch(const Backend& b, const Choices& choices, const TokenTree& tree,
                         View predictions, size_t room) {
    if (choices.empty() || choices.size() > 16 || choices.size() != tree.paths.size() ||
        predictions.size() != tree.rows.size())
        throw std::invalid_argument("invalid tree logits");
    TreeChoice best{};
    Tokens p;
    for (size_t s = 0; s < tree.paths.size(); s++) {
        p.clear();
        // 公开的行表可被实验代码修改。只看总行数无法识别越界、误接兄弟或换了候选的路径。
        const auto& path = tree.paths[s];
        const auto& ids = choices[s].ids;
        if (ids.empty() || path.size() != ids.size() + 1 || path.front() != 0)
            throw std::invalid_argument("malformed tree path");
        for (size_t j = 0; j < path.size(); ++j) {
            const auto i = path[j];
            if (i >= predictions.size() || !(tree.rows[i].mask & (1u << s)) ||
                (j && (i <= path[j - 1] || tree.rows[i].token != ids[j - 1])))
                throw std::invalid_argument("tree path does not match batch");
            p.push_back(predictions[i]);
        }
        const auto v = verify(b, choices[s].ids, p, room);
        if (!s || v.accepted > best.verdict.accepted)
            best = {s, v};
    }
    return best;
}
void keep_branch(Backend& b, int winner) {
    // 下一轮始终以 0 为主路径。先保留赢家，若赢家不是 0，就把其所有权转回
    // 0 后再移除原 ID。错序会把还要共享的前缀一并释放。
    if (winner < 0 || winner >= b.limits().sequences || b.past(winner) == 0)
        throw std::invalid_argument("invalid winner");
    b.keep(winner);
    if (winner != 0) {
        b.copy(winner, 0);
        if (!b.truncate(0, winner))
            throw std::runtime_error("cannot drop previous winner");
    }
    for (int i = 1; i < b.limits().sequences; ++i)
        if (b.past(i))
            throw std::logic_error("branch KV leak");
}
} // namespace aspec

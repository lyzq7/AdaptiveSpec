#pragma once
#include "adaptivespec/draft.hpp"
#include "adaptivespec/verify.hpp"
namespace aspec {
// 第 27、37、97、130 讲。一个叶子对应一个 sequence ID。rows[0] 是 pending，
// 每条 paths[i] 是从根到该候选的行号，故 paths[i][j] 预测候选的第 j 枚。
// 相同前缀合并，绝不合并“不同祖先的相同 token”。树对象为一轮请求独占。
struct TokenTree {
    std::vector<Row> rows;
    std::vector<std::vector<size_t>> paths;
    TokenTree(Token pending, int past, const Choices& candidates);
};
struct TreeChoice {
    size_t branch;
    Verdict verdict;
};
Tokens evaluate_tree(Backend& b, const TokenTree& tree, const Control& ctl = {});
TreeChoice select_branch(const Backend& b, const Choices& choices, const TokenTree& tree,
                         View predictions, size_t room);
void keep_branch(Backend& b, int winner);
} // namespace aspec

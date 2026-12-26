#pragma once
#include "adaptivespec/draft.hpp"
namespace aspec {
// 工厂产物拥有辅助模型。target 的生命周期必须覆盖产物；两个上下文都只允许单写者。
std::unique_ptr<DraftGenerator> auxiliary_model(Backend& target, const std::string& file);
std::unique_ptr<DraftGenerator> dflash2_model(Backend& target, const std::string& file);
// 第 97 讲的路径验证扩展。lattice 的每行是 C 个候选 ID + C×C 个转移分数及填充。
// 步 0 是目标的已知 pending。第一条为逐行贪心，额外分支按局部备选拓展。
Choices walk_lattice(std::span<const float> lattice, int stride, int top, int k, int width, int vocab);
} // namespace aspec

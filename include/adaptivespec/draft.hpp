#pragma once
#include "adaptivespec/backend.hpp"
#include <unordered_map>

namespace aspec {
struct Candidate {
    Tokens ids;
    int match = 0; // 历史后缀命中长度；学习型草稿为 0
    bool operator==(const Candidate&) const = default;
};
using Choices = std::vector<Candidate>;

// Handbook 96、97、130。每次请求先 reset，随后传入只增不改的已提交历史。
// 输出拥有自己的 token；不能将候选先写入历史，否则被拒绝的 token 会污染索引。
// 一个生成器只归当前推理线程所有。返回空向量合法，表示此轮回退到普通 decode。
class DraftGenerator {
  public:
    virtual ~DraftGenerator() = default;
    virtual bool needs_features() const { return false; }
    virtual void begin() { reset(); }
    // 仅传递本次前向中留下的行号。拒绝的行、被丢弃的兄弟和未计算的补偿都不进入草稿 KV。
    virtual void consume(int, std::span<const size_t>, const Control&) {}
    virtual void reset() noexcept = 0;
    virtual Choices propose(View history, int k, int width, const Control& ctl = {}) = 0;
};
// 前两个布局保留为可复现的实验对照，默认索引使用两块连续数组。
enum class NGramIndex { Scan, Map, Flat };
class NGram final : public DraftGenerator {
  public:
    explicit NGram(bool indexed = true, int order = 8)
        : NGram(indexed ? NGramIndex::Flat : NGramIndex::Scan, order) {}
    explicit NGram(NGramIndex index, int order = 8);
    void reset() noexcept override;
    Choices propose(View history, int k, int width, const Control& ctl = {}) override;
    size_t indexed_pairs() const { return next_end_ - 2; }

  private:
    NGramIndex index_;
    std::vector<uint32_t> heads_, previous_;
    int order_;
    size_t next_end_ = 2;
    std::unordered_map<uint64_t, std::vector<uint32_t>> buckets_;
};
} // namespace aspec

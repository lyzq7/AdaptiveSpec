// 输入只增的历史和候选预算，输出拥有副本的续写。扫描提供朴素真值，索引省掉大多数无关位置。
// 历史位置存 32 位下标，冲突仍比较原 ID。每请求独占一个索引，换历史必须先 reset。
// Handbook 第 130 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/130
// 验证　build/debug/unit_tests --gtest_filter=Draft.RandomDifferential
#include "adaptivespec/draft.hpp"
#include <algorithm>
#include <bit>
#include <tuple>
#include <utility>
namespace aspec {
namespace {
// 最后两个 ID 无损拼成 64 位键，命中后仍精确验证更长的 token 后缀。
// end 指向后继 token，本身不参与匹配，因而永远至少能复制一个后继。
uint64_t pair_key(View h, size_t end) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(h[end - 2])) << 32) |
           static_cast<uint32_t>(h[end - 1]);
}
struct Hit {
    size_t matched, count, end;
    auto score() const { return std::tuple{matched, count, end}; }
    View span(View h) const { return h.subspan(end, count); }
};
} // namespace
NGram::NGram(NGramIndex index, int order) : index_(index), order_(order) {
    if (order < 2 || order > 64)
        throw std::invalid_argument("n-gram order must be 2..64");
}
void NGram::reset() noexcept {
    next_end_ = 2;
    buckets_.clear();
    heads_.clear();
    previous_.clear();
}
Choices NGram::propose(View h, int k, int width, const Control& ctl) {
    ctl.check();
    if (k < 0 || k > 64 || width < 1 || width > 16 || h.size() > 131072)
        throw std::invalid_argument("invalid draft bounds");
    const size_t n = h.size();
    if (n < 3 || !k)
        return {};
    const size_t cap = static_cast<size_t>(k), w = static_cast<size_t>(width);
    // 第 130 讲的后缀查找。对 [a,b,c,d,a,b]，end=2 匹配 [a,b]；
    // 候选来自 h[2:]，不推断任何未出现的未来 ID。重叠的重复序列允许命中。
    // 线性版本枚举 n-2 个 end；增量索引只看同一对的 m 个 end，O(增量+m*(order+w*k))。
    // 极端全重复 m≈n，找到足够个满分候选就提前结束。索引空间 O(n)，
    // 只保存下标，不保存 span，扩容或切换输入容器不会留下悬空指针。
    std::vector<Hit> best;
    auto visit = [&](size_t end) {
        size_t len = 0;
        while (len < static_cast<size_t>(order_) && len < end && h[end - 1 - len] == h[n - 1 - len])
            ++len;
        if (len < 2)
            return false;
        const Hit hit{len, std::min(cap, n - end), end};
        if (best.size() == w && hit.score() <= best.back().score())
            return false;
        // 先比较匹配长度，再偏好能提供完整 k 的续写、最后选最近的一次。
        // 相同续写只保留最强证据，避免树的不同叶子验证同一串。
        auto same = std::find_if(best.begin(), best.end(), [&](Hit other) {
            return std::ranges::equal(hit.span(h), other.span(h));
        });
        if (same != best.end()) {
            if (same->score() >= hit.score())
                return false;
            best.erase(same);
        }
        auto place = std::find_if(best.begin(), best.end(),
                                  [&](Hit other) { return other.score() < hit.score(); });
        best.insert(place, hit);
        if (best.size() > w)
            best.pop_back();
        return best.size() == w && best.back().matched == static_cast<size_t>(order_) &&
               best.back().count == cap;
    };
    if (index_ != NGramIndex::Scan && n < next_end_)
        throw std::logic_error("non-monotonic history; reset draft first");
    if (index_ == NGramIndex::Flat) {
        // 0 是空链哨兵，合法 end 从 2 起。哈希碰撞时 visit 仍逐个 token 核对，
        // 因此冲突只影响速度。扩容时利用已有历史重建链表，摊还 O(1) 插入。
        // 数组每项只占四字节。以 32768 个随机 ID 为例，无需上万次节点分配。
        if (n > heads_.size()) {
            const auto bucket_count = std::max<size_t>(64, std::bit_ceil(n));
            previous_.resize(bucket_count);
            heads_.assign(bucket_count, 0);
            next_end_ = 2;
        }
        auto bucket = [&](size_t end) {
            const uint64_t x = pair_key(h, end) * 0x9e3779b97f4a7c15ULL;
            return (x ^ (x >> 32)) & (heads_.size() - 1);
        };
        for (; next_end_ < n; ++next_end_) {
            auto& head = heads_[bucket(next_end_)];
            previous_[next_end_] = std::exchange(head, static_cast<uint32_t>(next_end_));
        }
        for (uint32_t j = heads_[bucket(n)]; j; j = previous_[j])
            if (visit(j))
                break;
    } else if (index_ == NGramIndex::Map) {
        for (; next_end_ < n; ++next_end_)
            buckets_[pair_key(h, next_end_)].push_back(static_cast<uint32_t>(next_end_));
        const auto it = buckets_.find(pair_key(h, n));
        if (it == buckets_.end())
            return {};
        for (auto j = it->second.rbegin(); j != it->second.rend(); ++j)
            if (visit(*j))
                break;
    } else {
        for (size_t end = n - 1; end >= 2; --end)
            if (visit(end))
                break;
    }
    Choices out;
    out.reserve(best.size());
    for (auto hit : best) {
        auto ids = hit.span(h);
        out.push_back({Tokens(ids.begin(), ids.end()), static_cast<int>(hit.matched)});
    }
    return out;
}
} // namespace aspec

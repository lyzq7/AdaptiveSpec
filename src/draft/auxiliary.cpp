// 目标只提供兼容性参考，独立草稿持有第二套权重、上下文和 O(S) 个已计算 ID。不可并发重用。
// 若已猜 a,b,c 而目标接受 a 后改为 x，只能复用到 a。后面的 b,c 必须被删除。
// Handbook 第 96 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96
// 验证　build/debug/learned_tests --gtest_filter=Learned.Auxiliary
#include "../backend/native.hpp"
#include "adaptivespec/learned.hpp"
#include <algorithm>
#include <cstring>
namespace aspec {
namespace {
// 第 96 讲：辅助模型逐步生成。缓存已评估 token，重新进入时只需从首次
// 分歧处截断。最坏一次额外 prefill 加 K-1 次 decode。额外 KV 归小模型所有。
// 逐 ID 比较词表与特殊标记，避免直接把不同 tokenizer 的整数传给目标模型。
class Auxiliary final : public DraftGenerator {
    std::unique_ptr<Backend> model_;
    Tokens computed_;
    size_t aligned_ = 0;

  public:
    Auxiliary(Backend& target, const std::string& file) {
        auto limits = target.limits();
        limits.sequences = 1;
        model_ = load_model(file, limits);
        auto* a = llama_model_get_vocab(llama_get_model(native(target)));
        auto* b = llama_model_get_vocab(llama_get_model(native(*model_)));
        if (target.vocab_size() != model_->vocab_size())
            throw std::invalid_argument("different vocab sizes");
        for (Token t = 0; t < target.vocab_size(); ++t) {
            if (std::strcmp(llama_vocab_get_text(a, t), llama_vocab_get_text(b, t)) ||
                llama_vocab_get_attr(a, t) != llama_vocab_get_attr(b, t) ||
                target.eog(t) != model_->eog(t))
                throw std::invalid_argument("incompatible draft vocabulary");
        }
        computed_.reserve(limits.context);
    }
    void reset() noexcept override {
        model_->clear();
        computed_.clear();
        aligned_ = 0;
    }
    Choices propose(View h, int k, int width, const Control& ctl) override {
        if (k == 0)
            return {};
        if (k < 0 || k > 64 || width != 1 || h.empty() || aligned_ > h.size() ||
            h.size() + k > static_cast<size_t>(model_->limits().context))
            throw std::invalid_argument("invalid auxiliary draft");
        size_t same = aligned_;
        while (same < h.size() && same < computed_.size() && h[same] == computed_[same])
            ++same;
        // last token 的 logits 可能已经被后续草稿覆盖，至少重新消费这一个位置。
        same = std::min(same, h.size() - 1);
        if (same < computed_.size() && !model_->truncate(static_cast<int>(same))) {
            model_->clear();
            same = 0;
        }
        computed_.resize(same);
        Token pred = model_->ingest(h.subspan(same), static_cast<int>(same), ctl);
        computed_.insert(computed_.end(), h.begin() + same, h.end());
        aligned_ = h.size();
        Choices output(1);
        for (int i = 0; i < k; ++i) {
            output.front().ids.push_back(pred);
            if (model_->eog(pred) || i == k - 1)
                break;
            computed_.push_back(pred);
            pred = model_->linear(View{&pred, 1}, model_->past(), false, ctl).front();
        }
        return output;
    }
};
} // namespace
std::unique_ptr<DraftGenerator> auxiliary_model(Backend& target, const std::string& file) {
    return std::make_unique<Auxiliary>(target, file);
}
} // namespace aspec

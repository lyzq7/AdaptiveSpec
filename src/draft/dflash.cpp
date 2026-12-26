// 借用目标指针，独占草稿上下文和特征缓冲。构造与释放顺序要求目标活得更久。
// M 行中的 T 行通过验证时，拼接开销和暂存空间为 O(T·L·D)。模型图另计，验证结论只来自目标。
// 第 97 讲提供特征与树的背景。第二代选择器的专门来源及适配限制见 docs/14-dflash2.md。
// Handbook 第 97 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/97
// 验证　build/debug/learned_tests --gtest_filter=Learned.FeatureInjectionAndRollback
#include "../backend/native.hpp"
#include "adaptivespec/learned.hpp"
#include <algorithm>
#include <array>
#include <cstring>
namespace aspec {
namespace {
// 第 96、97 讲提供投机和树的基础。DFlash2 的具体实现来自额外研究，见 docs/14-dflash2.md。
// 这里不调用第三方生成循环：只通过 llama.h 执行目标特征提取、草稿上下文注入与
// 非因果块前向。专为已核对的 Qwen3-1.7B 组合设计，不按相似模型名称猜兼容性。
class DFlash final : public DraftGenerator {
    Backend& owner_;
    llama_context* target_;
    Counters previous_{};
    int vocab_, hidden_, stride_, top_, block_, mask_;
    bool active_ = false;
    std::vector<int32_t> layers_;
    std::vector<float> features_;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model_{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch_{nullptr,
                                                                             llama_batch_ext_free};
    auto memory() const { return llama_get_memory(ctx_.get()); }
    int past() const { return llama_memory_seq_pos_max(memory(), 0) + 1; }
    void mark(int idx, int pos) {
        llama_pos p = pos;
        if (idx < 0 || !llama_batch_ext_set_pos(batch_.get(), idx, &p) ||
            !llama_batch_ext_set_output_logits(batch_.get(), idx, false))
            throw std::runtime_error("DFlash2 batch entry rejected");
    }
    void execute(const Control& ctl) {
        ctl.check();
        auto rc = llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get());
        if (rc != 0)
            throw std::runtime_error("DFlash2 forward failed: " + std::to_string(rc));
        llama_synchronize(ctx_.get());
        ctl.check();
    }

  public:
    DFlash(Backend& target, const std::string& file)
        : owner_(target), target_(native(target)), vocab_(target.vocab_size()) {
        auto c = target.limits();
        const auto* target_model = llama_get_model(target_);
        std::array<char, 64> buf{};
        hidden_ = llama_model_n_embd(target_model);
        llama_model_meta_val_str(target_model, "general.architecture", buf.data(), buf.size());
        if (std::string_view(buf.data()) != "qwen3" || hidden_ != 2048 ||
            llama_model_n_layer(target_model) != 28 || vocab_ != 151936 || c.batch < 8)
            throw std::invalid_argument("DFlash2 integration requires Qwen3-1.7B and batch >= 8");
        auto params = llama_model_default_params();
        params.n_gpu_layers = c.gpu_layers;
        model_.reset(llama_model_load_from_file(file.c_str(), params));
        auto* m = model_.get();
        if (!m || llama_model_dflash_variant(m) != LLAMA_DFLASH_VARIANT_DFLASH2)
            throw std::invalid_argument("not a DFlash2 selector model");
        stride_ = llama_model_n_embd(m);
        top_ = llama_model_dflash_selector_top_k(m);
        auto n = llama_model_target_layer_ids_n(m);
        const auto* ids = llama_model_target_layer_ids(m);
        mask_ = llama_vocab_mask(llama_model_get_vocab(m));
        if (!n || !ids || n > 28 || top_ < 2 || top_ > 128 || stride_ != hidden_ ||
            top_ * (top_ + 1) > stride_ || mask_ < 0 || mask_ >= vocab_ ||
            llama_model_meta_val_str(m, "dflash.block_size", buf.data(), buf.size()) <= 0)
            throw std::invalid_argument("DFlash2 metadata incompatible");
        block_ = std::stoi(buf.data());
        if (block_ != 8)
            throw std::invalid_argument("expected block size 8");
        layers_.assign(ids, ids + n);
        for (int id : layers_)
            if (id < 0 || id >= 28)
                throw std::invalid_argument("feature layer outside target");
        const bool causal =
            llama_model_meta_val_str(m, "dflash.attention.causal", buf.data(), buf.size()) > 0 &&
            std::string_view(buf.data()) == "true";
        auto p = llama_context_default_params();
        p.ctx_other = target_;
        p.n_ctx = c.context + block_;
        p.n_batch = p.n_ubatch = c.batch;
        p.n_seq_max = 1;
        p.n_threads = p.n_threads_batch = c.threads;
        p.kv_unified = true;
        p.flash_attn_type = c.flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx_.reset(llama_init_from_model(m, p));
        if (!ctx_ || !memory())
            throw std::runtime_error("cannot create DFlash2 context");
        llama_set_embeddings_nextn(ctx_.get(), true, false);
        llama_set_causal_attn(ctx_.get(), causal);
        batch_.reset(llama_batch_ext_init(ctx_.get()));
        if (!batch_)
            throw std::bad_alloc();
    }
    ~DFlash() override { reset(); }
    bool needs_features() const override { return true; }
    void begin() override {
        reset();
        for (int layer : layers_)
            llama_set_embeddings_layer_inp(target_, layer, true);
        previous_ = owner_.stats();
        active_ = true;
    }
    void reset() noexcept override {
        if (active_)
            for (int layer : layers_)
                llama_set_embeddings_layer_inp(target_, layer, false);
        active_ = false;
        llama_memory_clear(memory(), false);
    }
    void consume(int first, std::span<const size_t> rows, const Control& ctl) override {
        if (!active_ || rows.empty() || past() != first)
            throw std::logic_error("DFlash2 feature cursor mismatch");
        // 例：batch 上限 256 但最后一块只有 3 行，读取第 4 行可能得到旧请求残留。
        // 只接受刚刚完成的一次前向的行。树赢家的物理行号可以有间隔，必须严格递增。
        const auto current = owner_.stats();
        const auto batch = current - previous_;
        if (batch.calls != 1 || batch.rows < 1 || rows.size() > static_cast<size_t>(batch.rows) ||
            owner_.past() != first + static_cast<int>(rows.size()))
            throw std::logic_error("missing or stale target activation batch");
        for (size_t j = 0; j < rows.size(); ++j)
            if (rows[j] >= static_cast<size_t>(batch.rows) || (j && rows[j] <= rows[j - 1]))
                throw std::out_of_range("feature row outside current path");
        // T 个有效节点、L 个抽取层。拼接 L 份 [M,D] 中的选定行到 [T,L*D]。
        // 原始指针属 target，只在下一次 process 前有效。复用暂存区，最多 B 行。
        const size_t dim = layers_.size() * hidden_;
        features_.resize(rows.size() * dim);
        for (size_t l = 0; l < layers_.size(); l++) {
            auto* src = llama_get_embeddings_layer_inp(target_, layers_[l]);
            if (!src)
                throw std::runtime_error("DFlash2 target activation unavailable");
            for (size_t j = 0; j < rows.size(); j++) {
                std::copy_n(src + rows[j] * hidden_, hidden_, features_.data() + j * dim + l * hidden_);
            }
        }
        auto* b = batch_.get();
        llama_batch_ext_clear(b);
        for (size_t j = 0; j < rows.size(); j++) {
            int idx = llama_batch_ext_add_embd(b, 0, {features_.data() + j * dim, 1, dim});
            mark(idx, first + static_cast<int>(j));
        }
        execute(ctl);
        if (past() != first + static_cast<int>(rows.size()))
            throw std::runtime_error("failed to inject features");
        previous_ = current;
    }
    Choices propose(View h, int k, int width, const Control& ctl) override {
        if (!k)
            return {};
        if (k < 0 || k > 64 || width < 1 || width > 16 ||
            h.size() > static_cast<size_t>(owner_.limits().context))
            throw std::invalid_argument("invalid DFlash2 draft");
        if (!active_ || h.empty() || past() != static_cast<int>(h.size()) - 1)
            throw std::logic_error("draft prefix mismatch");
        auto* b = batch_.get();
        llama_batch_ext_clear(b);
        const int pos = past();
        // [pending,MASK×7] 一次去噪。草稿可双向关注，目标仍须使用因果掩码。
        for (int i = 0; i < block_; i++)
            mark(llama_batch_ext_add_token(b, 0, i ? mask_ : h.back()), pos + i);
        execute(ctl);
        const float* data = llama_get_embeddings_nextn(ctx_.get());
        if (!data)
            throw std::runtime_error("DFlash2 lattice unavailable");
        auto out = walk_lattice({data, static_cast<size_t>(block_) * stride_}, stride_, top_,
                                std::min(k, block_ - 1), width, vocab_);
        if (past() != pos && (!llama_memory_seq_rm(memory(), 0, pos, -1) || past() != pos))
            throw std::runtime_error("cannot remove draft block");
        return out;
    }
};
} // namespace
std::unique_ptr<DraftGenerator> dflash2_model(Backend& target, const std::string& file) {
    return std::make_unique<DFlash>(target, file);
}
} // namespace aspec

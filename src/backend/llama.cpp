// 把 GGUF 的模型图、词表和物理缓存限制在适配层。模型由调用线程持有，后端内部可用多线程。
// 行表填充按序列位数计，读取 R 行分数需 O(RV)，只把 R 个 ID 交给上层，logits 指针不外逃。
// Handbook 第 124 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/124
// 验证　build/debug/real_tests --gtest_filter=Real.Tokenizer
#include "adaptivespec/backend.hpp"

#include "native.hpp"
#include "top1.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <ggml-backend.h>
#include <limits>

namespace aspec {
namespace {
// 第 123、124 讲。静态运行时在首个模型加载时初始化，在所有请求与模型销毁后清理。
// 默认由 CLI / HTTP 序列化错误，避免泄露模型路径和把协作式取消误报为后端故障。
struct Runtime {
    Runtime() {
        llama_log_set(
            [](ggml_log_level level, const char* msg, void*) {
                static const bool verbose = std::getenv("ASPEC_LLAMA_VERBOSE") != nullptr;
                (void)level;
                if (verbose)
                    std::fputs(msg, stderr);
            },
            nullptr);
        llama_backend_init();
    }
    ~Runtime() { llama_backend_free(); }
};
void require(bool ok, const char* reason) {
    if (!ok)
        throw std::runtime_error(reason);
}
class Llama final : public Backend {
    // 析构顺序与声明相反：batch 先销毁，context 次之，最后释放 mmap 权重。vocab 为模型内借用视图。
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model_{nullptr, llama_model_free};
    const llama_vocab* vocab_{};
    Control current_;
    SamplerPtr sampler_{nullptr, llama_sampler_free};
    llama_sampler_seq_config sampling_{};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch_{nullptr,
                                                                             llama_batch_ext_free};
    uint64_t kv_bytes_{};
    auto memory() const { return llama_get_memory(ctx_.get()); }
    void validate_seq(int seq) const {
        if (seq < 0 || seq >= limits().sequences)
            throw std::out_of_range("sequence");
    }
    std::string meta(const std::string& name) const {
        std::array<char, 128> buf{};
        const int n = llama_model_meta_val_str(model_.get(), name.c_str(), buf.data(), buf.size());
        return n > 0 && n < static_cast<int>(buf.size()) ? std::string(buf.data(), n) : "";
    }

  public:
    Llama(const std::string& path, Limits c) : Backend(c) {
        static Runtime runtime;
        require(!c.gpu_layers || llama_supports_gpu_offload(), "no GPU offload backend available");
        auto params = llama_model_default_params();
        params.n_gpu_layers = c.gpu_layers;
        params.load_mode = LLAMA_LOAD_MODE_MMAP;
        model_.reset(llama_model_load_from_file(path.c_str(), params));
        auto* m = model_.get();
        require(m, "failed to load GGUF");
        require(!llama_model_has_encoder(m) && llama_model_has_decoder(m) &&
                    !llama_model_is_recurrent(m) && !llama_model_is_hybrid(m) &&
                    !llama_model_is_diffusion(m) && llama_model_n_swa(m) == 0,
                "expected a full-attention causal decoder");
        require(c.context <= llama_model_n_ctx_train(m), "context beyond model training window");
        vocab_ = llama_model_get_vocab(m);
        require(vocab_ && vocab_size() > 0, "model has no vocabulary");
        // 第 39、69、71 讲。Qwen3 的 head_dim 未必等于 hidden/n_head。
        // K/V 各 [layers, S, kv_heads, head_dim]，FP16 各占 2 bytes；不含对齐和工作区。
        auto arch = meta("general.architecture");
        auto dim = [&](std::string_view key) {
            auto v = meta(arch + ".attention." + std::string(key));
            return v.empty() ? llama_model_n_embd(m) / llama_model_n_head(m) : std::stoi(v);
        };
        kv_bytes_ = 2ULL * llama_model_n_layer(m) * llama_model_n_head_kv(m) *
                    (dim("key_length") + dim("value_length"));
        auto p = llama_context_default_params();
        p.n_ctx = c.context;
        p.n_batch = c.batch;
        p.n_ubatch = c.batch;
        p.n_seq_max = c.sequences;
        p.kv_unified = true;
        p.n_threads = c.threads;
        p.n_threads_batch = c.threads;
        p.type_k = GGML_TYPE_F16;
        p.type_v = GGML_TYPE_F16;
        p.flash_attn_type = c.flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        p.offload_kqv = c.gpu_layers > 0;
        p.no_perf = true;
        if (c.hip_argmax) {
            if (c.gpu_layers <= llama_model_n_layer(m))
                throw std::invalid_argument("hip_argmax requires output projection on GPU");
            sampler_ = hip_top1_chain();
            sampling_ = {0, sampler_.get()};
            p.samplers = &sampling_;
            p.n_samplers = 1;
            // 只限制需要返回的预测行，不影响长 prompt 的分块大小。
            p.n_outputs_max = p.n_outputs_max_per_seq = std::min(9, c.batch);
        }
        ctx_.reset(llama_init_from_model(m, p));
        require(ctx_ && memory(), "failed to allocate context");
        require(llama_n_ctx(ctx_.get()) >= static_cast<uint32_t>(c.context) &&
                    llama_n_ubatch(ctx_.get()) >= static_cast<uint32_t>(c.batch),
                "insufficient physical batch capacity");
        batch_.reset(llama_batch_ext_init(ctx_.get()));
        require(bool(batch_), "batch allocation failed");
        llama_set_abort_callback(
            ctx_.get(),
            [](void* data) noexcept {
                auto& ctl = *static_cast<const Control*>(data);
                return ctl.stop.stop_requested() ||
                       (ctl.deadline != Clock::time_point::max() && Clock::now() >= ctl.deadline);
            },
            &current_);
    }
    llama_context* handle() const { return ctx_.get(); }
    double device_free_ratio() const override {
        if (!limits().gpu_layers)
            return -1.;
        // 单卡后端可查到全设备容量。多卡不能据此假设所有设备都拥有相同余量。
        if (auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
            size_t free_bytes = 0, total = 0;
            ggml_backend_dev_memory(dev, &free_bytes, &total);
            if (total && free_bytes <= total)
                return double(free_bytes) / total;
        }
        return -1.;
    }
    uint64_t weights_bytes() const override { return llama_model_size(model_.get()); }
    uint64_t kv_bytes_per_token() const override { return kv_bytes_; }
    int vocab_size() const override { return llama_vocab_n_tokens(vocab_); }
    bool eog(Token id) const override {
        return id >= 0 && id < vocab_size() && llama_vocab_is_eog(vocab_, id);
    }
    Tokens tokenize(std::string_view text) const override {
        if (text.empty() || text.size() > 1U << 20)
            throw std::invalid_argument("prompt must be 1..1048576 bytes");
        const auto n = static_cast<int>(text.size());
        // 普通补全接口不解析用户字符串中的控制符；EOG 只由模型预测产生。
        int count = llama_tokenize(vocab_, text.data(), n, nullptr, 0, true, false);
        require(count < 0 && count != std::numeric_limits<int>::min(), "tokenization failed");
        Tokens ids(-count);
        require(llama_tokenize(vocab_, text.data(), n, ids.data(), -count, true, false) == -count,
                "tokenizer length changed");
        return ids;
    }
    std::string piece(Token id) const override {
        if (id < 0 || id >= vocab_size())
            throw std::out_of_range("token");
        std::array<char, 128> buf;
        int n = llama_token_to_piece(vocab_, id, buf.data(), buf.size(), 0, false);
        if (n >= 0)
            return {buf.data(), static_cast<size_t>(n)};
        require(n != std::numeric_limits<int>::min(), "oversized token");
        std::string piece(-n, '\0');
        require(llama_token_to_piece(vocab_, id, piece.data(), -n, 0, false) == -n, "piece error");
        return piece;
    }
    int past(int seq) const override {
        validate_seq(seq);
        return llama_memory_seq_pos_max(memory(), seq) + 1;
    }
    void clear() noexcept override { llama_memory_clear(memory(), false); }
    bool truncate(int pos, int seq) override {
        if (pos < 0 || pos > past(seq))
            throw std::out_of_range("truncate outside KV");
        return llama_memory_seq_rm(memory(), seq, pos, -1) && past(seq) == pos;
    }
    void copy(int src, int dst) override {
        if (src == dst || !past(src) || past(dst))
            throw std::invalid_argument("invalid prefix copy");
        llama_memory_seq_cp(memory(), src, dst, 0, -1);
        require(past(src) == past(dst), "inconsistent shared prefix");
    }
    void keep(int seq) override {
        validate_seq(seq);
        llama_memory_seq_keep(memory(), seq);
    }

  private:
    Tokens execute(std::span<const Row> rows, const Control& ctl) override {
        // 第 27、96、97、130 讲。历史 S，新行 M。逻辑注意力分数 [H,M,S+M]；
        // 每个 query 只读与它同一路径且位置不更晚的 K/V。多序列通过掩码共享树祖先。
        // 唯一的 process 在填表循环之外。n_ubatch >= M，绝不循环逐 token 验证。
        if (sampler_ && std::ranges::count_if(rows, [](const Row& r) { return r.output; }) > 9)
            throw std::invalid_argument("hip_argmax allows at most 9 predictions per batch");
        auto* b = batch_.get();
        llama_batch_ext_clear(b);
        for (auto row : rows) {
            const int idx = llama_batch_ext_add_token(b, std::countr_zero(row.mask), row.token);
            require(idx >= 0, "batch add failed");
            for (auto bits = row.mask & (row.mask - 1); bits; bits &= bits - 1)
                require(llama_batch_ext_add_seq(b, idx, std::countr_zero(bits)),
                        "batch add_seq failed");
            require(llama_batch_ext_set_pos(b, idx, &row.pos) &&
                        llama_batch_ext_set_output_logits(b, idx, row.output),
                    "batch metadata rejected");
        }
        current_ = ctl;
        const int rc = llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, b);
        if (rc != 0) {
            ctl.check();
            throw std::runtime_error("llama_process failed: " + std::to_string(rc));
        }
        // 第一个 logits getter 可能触发设备同步，划归前向而非采样。
        llama_synchronize(ctx_.get());
        auto t = Clock::now();
        Tokens out;
        out.reserve(rows.size());
        for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i].output) {
                if (sampler_) {
                    const int row = static_cast<int>(i);
                    const Token id = llama_get_sampled_token_ith(ctx_.get(), row);
                    require(id >= 0 && id < vocab_size(), "missing or invalid device argmax");
                    require(llama_get_sampled_logits_count_ith(ctx_.get(), row) == 0,
                            "unexpected logits transfer");
                    out.push_back(id);
                    continue;
                }
                const auto* p = llama_get_logits_ith(ctx_.get(), static_cast<int>(i));
                require(p, "missing logits");
                out.push_back(greedy({p, static_cast<size_t>(vocab_size())}));
            }
        stats_.sample_ms += elapsed_ms(t);
        return out;
    }
};
} // namespace
llama_context* native(Backend& b) {
    return dynamic_cast<Llama&>(b).handle();
}
std::unique_ptr<Backend> load_model(const std::string& path, Limits c) {
    return std::make_unique<Llama>(path, c);
}
} // namespace aspec

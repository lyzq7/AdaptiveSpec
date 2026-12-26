#pragma once
// 第 73 讲 https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/73
// 设备端无状态贪心。一个 context 借用一条链，链由 Llama 持有到 context 释放后。
// 传统路径取回 [M,V]，这里用 ggml 把每行归约成一个 ID，主机只查 M 个 int32。
// 图仍执行完整投影。减少的是采样边界的传输量，不能把它当作计算量下降了 V 倍。
// 运行 scripts/test.sh hip -R 'top1|kernels'，同时检查真模型序列与人工并列例。
#include "adaptivespec/backend.hpp"
#include <ggml-backend.h>
#include <llama.h>
namespace aspec {
using SamplerPtr = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
inline SamplerPtr hip_top1_chain() {
#ifndef ASPEC_GGML_HIP
    throw std::invalid_argument("hip_argmax requires the HIP build");
#else
    static llama_sampler_i iface = [] {
        llama_sampler_i f{};
        f.name = [](const llama_sampler*) { return "aspec_top1"; };
        // 接口要求有主机 apply。这里保留与主机贪心一致的行为，仅用于独立调用此 sampler。
        f.apply = [](llama_sampler*, llama_token_data_array* input) {
            std::vector<float> scores;
            scores.reserve(input->size);
            for (size_t i = 0; i < input->size; ++i)
                scores.push_back(input->data[i].logit);
            input->selected = greedy(scores);
        };
        f.backend_init = [](llama_sampler*, ggml_backend_buffer_type_t bt, uint32_t outputs) {
            auto* dev = ggml_backend_buft_get_device(bt);
            return dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU && outputs <= 9;
        };
        f.backend_apply = [](llama_sampler*, ggml_context* g, ggml_cgraph*, llama_sampler_data* d) {
            // 这是链中唯一的采样器，词表行按原 ID 排列，不存在 top-k 重排。
            d->sampled = ggml_argmax(g, d->logits);
            ggml_set_name(d->sampled, "aspec_top1");
            // 指针已由 argmax 的输入边保留。若还把 logits 标为 sampler 输出，上游会回传整行。
            d->logits = nullptr;
        };
        return f;
    }();
    SamplerPtr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()),
                     llama_sampler_free);
    SamplerPtr sampler(llama_sampler_init(&iface, nullptr), llama_sampler_free);
    if (!chain || !sampler)
        throw std::bad_alloc();
    llama_sampler_chain_add(chain.get(), sampler.get());
    (void)sampler.release();
    return chain;
#endif
}
} // namespace aspec

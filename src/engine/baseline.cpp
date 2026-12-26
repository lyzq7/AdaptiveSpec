// 单会话借用后端。只使用单步条件预测，避免把草稿错误带入对照。结果和回调都包含 EOG 的 ID。
// Handbook 第 68 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/68
// 验证　build/debug/real_tests --gtest_filter=Real.IndependentGreedy
#include "session.hpp"
namespace aspec {
// Handbook 24、68、73、124–125。独立对照：一次 prefill 已得到首 token。
// 每次只消费刚刚输出的一个 token，最后一枚无须再计算。除后端外 O(P+N) 空间，
// 前向调用 ceil(P/B) + N - 1 次。禁止在这里复用投机状态机，否则错误会彼此抵消。
Result baseline(Backend& backend, const Request& req, const Control& ctl) {
    Session run(backend, req, ctl);
    Token next = run.start();
    int pos = run.result.prompt_tokens;
    while (!run.emit(next)) {
        next = backend.linear(View{&next, 1}, pos++, false, ctl).front();
    }
    return run.finish();
}
} // namespace aspec

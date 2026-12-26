#pragma once
#include "adaptivespec/engine.hpp"
#include <ctime>

namespace aspec {
// Handbook 68、70、81、125。一次会话借用 Backend 到结果返回，集中处理请求边界、
// 首 token 计时、终止与清理。基线与投机只共享记账部分，不共享接受/回滚逻辑。
// 构造失败时尚未写入 KV；前向从 start() 开始，异常展开也能保证清空。
class Session {
    Clock::time_point begin_ = Clock::now();
    std::clock_t cpu_ = std::clock();
    Counters before_;

  public:
    Backend& backend;
    const Request& req;
    const Control& ctl;
    Tokens prompt;
    Result result;
    int capacity{};
    Session(Backend&, const Request&, const Control&);
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session() { backend.clear(); }
    Token start(DraftGenerator* draft = nullptr);
    bool emit(Token);
    Result finish();
    int left() const { return capacity - static_cast<int>(result.ids.size()); }
};
} // namespace aspec

#pragma once
#include "adaptivespec/adaptive.hpp"
#include "adaptivespec/engine.hpp"
#include <nlohmann/json.hpp>
#include <optional>

namespace aspec {
using Json = nlohmann::json;
struct Task {
    Request request;
    std::string mode = "baseline";
    int k = 4;
    int width = 3;
    int timeout_ms = 60000;
    bool indexed = true;
    bool gate = true;
    bool trace = false;
};
Task parse_task(const Json& data);
Limits parse_limits(const Json& data);
int integer(const Json& data, std::string_view key, int fallback, int low, int high);
std::string serialize(const Json& j);
Json replay(const Json& j);
Json error_report(const std::exception& e);

// 本地 CLI 与 HTTP 使用相同的参数校验、策略分派、统计序列化。
// 进程只标定一次，但每次请求都新建策略和草稿，不跨请求泄漏历史或接受率。
class Runner {
    Backend& backend_;
    DraftGenerator* draft_;
    std::optional<Profile> profile_;
    double calibration_ms_ = 0;

  public:
    explicit Runner(Backend& b, DraftGenerator* draft = nullptr) : backend_(b), draft_(draft) {}
    const Profile& profile(const Control& ctl = {});
    Json run(const Task& task, Control ctl = {});
    Json metadata() const;
};
} // namespace aspec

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
    int min_match = 2;
};
Task parse_task(const Json& data);
Limits parse_limits(const Json& data);
int integer(const Json& data, std::string_view key, int fallback, int low, int high);
std::string serialize(const Json& j);
Json replay(const Json& j);
Json error_report(const std::exception& e);

// 本地 CLI 与 HTTP 使用相同的参数校验、策略分派、统计序列化。
// 每个 Runner 首次按需标定。策略和 NGram 每次新建，学习型草稿借用并逐请求重置。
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

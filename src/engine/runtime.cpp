// Runner 借用目标与可选草稿，禁止并发重入。标定随实例保留，短期策略与逻辑历史只属于本次调用。
// R 轮、N 项输出的报告遍历 O(R+N)。重放只重算动作，不能用实测日志推断没选过的动作时延。
// Handbook 第 123 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/123
// 验证　build/debug/unit_tests --gtest_filter=Runtime.RoundTrip
#include "adaptivespec/runtime.hpp"
#include <algorithm>
#include <limits>
#include <unordered_set>

namespace aspec {
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Profile, short_ctx, long_ctx, threads, gpu_layers, short_ms, long_ms,
                                   kv_bytes, weight_bytes)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Round, context, remaining, requested, candidate, proposed, rows,
                                   match, accepted, emitted, draft_ms, verify_ms, rollback_ms, wall_ms,
                                   free_ratio, rejected, reason)
namespace {
Strategy strategy(std::string_view name) {
    if (name == "hardware")
        return Strategy::Hardware;
    if (name == "cost")
        return Strategy::Cost;
    if (name == "acceptance")
        return Strategy::Acceptance;
    throw std::invalid_argument("mode must be baseline, fixed, tree, acceptance, cost or hardware");
}
void keys(const Json& obj, const std::unordered_set<std::string>& allowed) {
    if (!obj.is_object())
        throw std::invalid_argument("expected JSON object");
    for (const auto& [key, _] : obj.items())
        if (!allowed.contains(key))
            throw std::invalid_argument("unknown field: " + key);
}
Json report(const Result& r, const Task& task) {
    int64_t proposed = 0, accepted = 0, attempts = 0, rejected = 0, batches = 0, changes = 0;
    int64_t trimmed = 0;
    int last = -1;
    double draft = 0, verify = 0, rollback = 0;
    for (const auto& s : r.rounds) {
        draft += s.draft_ms;
        verify += s.verify_ms;
        rollback += s.rollback_ms;
        proposed += s.proposed;
        trimmed += s.candidate - s.proposed;
        accepted += s.accepted;
        rejected += s.rejected;
        attempts += s.proposed > 0;
        batches += s.rows > 1;
        changes += last != -1 && last != s.requested;
        last = s.requested;
    }
    // 基线没有候选，但仍有 decode 成本。forward_ms 含 sample_ms，不能重复相加。
    if (task.mode == "baseline")
        verify = std::max(0., r.target.forward_ms - r.prefill_ms);
    Json metrics = {{"ttft_ms", r.ttft_ms},
                    {"tpot_ms", r.tpot_ms()},
                    {"tokens_s", r.tps()},
                    {"latency_ms", r.latency_ms},
                    {"prefill_ms", r.prefill_ms},
                    {"prefill_calls", r.prefill_calls},
                    {"draft_ms", draft},
                    {"verify_ms", verify},
                    {"rollback_ms", rollback},
                    {"forward_ms", r.target.forward_ms},
                    {"sample_ms", r.target.sample_ms},
                    {"target_calls", r.target.calls},
                    {"target_rows", r.target.rows},
                    {"logit_rows", r.target.returned},
                    {"proposed", proposed},
                    {"trimmed", trimmed},
                    {"accepted", accepted},
                    {"rejects", rejected},
                    {"batched_calls", batches},
                    {"rounds", r.rounds.empty() ? r.ids.size() - 1 : r.rounds.size()},
                    {"switches", changes},
                    {"acceptance", proposed ? Json(double(accepted) / proposed) : Json(nullptr)},
                    {"mean_accepted", attempts ? Json(double(accepted) / attempts) : Json(nullptr)},
                    {"rss_kib", r.rss_kib},
                    {"peak_rss_kib", r.peak_rss_kib},
                    {"cpu_pct", r.latency_ms > 0 ? 100 * r.cpu_ms / r.latency_ms : 0.},
                    {"gpu_pct", nullptr},
                    {"vram_mib", nullptr}};
    Json j = {{"ok", true},
              {"mode", task.mode},
              {"k", task.k},
              {"indexed", task.indexed},
              {"gate", task.gate},
              {"min_match", task.min_match},
              {"schema", 2},
              {"ids", r.ids},
              {"text", r.text},
              {"stop", r.stop},
              {"prompt_tokens", r.prompt_tokens},
              {"generated", r.ids.size()},
              {"metrics", std::move(metrics)}};
    if (task.trace)
        j["trace"] = r.rounds;
    return j;
}
} // namespace
int integer(const Json& data, std::string_view key, int fallback, int low, int high) {
    if (!data.contains(key))
        return fallback;
    const auto& value = data.at(key);
    if (!value.is_number_integer() || value < low || value > high)
        throw std::invalid_argument(std::string(key) + " out of bounds or not an integer");
    return value.get<int>();
}
Task parse_task(const Json& j) {
    keys(j, {"prompt", "mode", "k", "max_tokens", "indexed", "timeout_ms", "trace", "width", "gate",
             "min_match"});
    Task t;
    t.request.prompt = j.at("prompt").get<std::string>();
    if (t.request.prompt.empty() || t.request.prompt.size() > 1048576)
        throw std::invalid_argument("prompt size");
    t.request.max_tokens = integer(j, "max_tokens", 32, 1, 131072);
    t.mode = j.value("mode", "baseline");
    t.width = integer(j, "width", 3, 1, 16);
    if (t.mode != "tree" && t.mode != "fixed" && t.mode != "baseline")
        strategy(t.mode);
    t.k = integer(j, "k", 4, 0, 64);
    for (auto key : {"indexed", "trace", "gate"})
        if (j.contains(key) && !j.at(key).is_boolean())
            throw std::invalid_argument("expected boolean");
    t.gate = j.value("gate", true);
    t.min_match = integer(j, "min_match", 2, 2, 8);
    if (t.min_match != 2 && (t.mode != "hardware" || !t.gate))
        throw std::invalid_argument("minimum match requires hardware gating");
    t.indexed = j.value("indexed", true);
    t.trace = j.value("trace", false);
    t.timeout_ms = integer(j, "timeout_ms", 60000, 1, 3600000);
    return t;
}
Limits parse_limits(const Json& j) {
    keys(j, {"context", "batch", "threads", "sequences", "gpu_layers", "flash", "hip_argmax"});
    Limits c;
    c.context = integer(j, "context", 2048, 2, 131072);
    c.batch = integer(j, "batch", std::min(256, c.context), 1, 4096);
    c.threads = integer(j, "threads", 6, 1, 256);
    c.sequences = integer(j, "sequences", 4, 1, 16);
    c.gpu_layers = integer(j, "gpu_layers", 0, 0, 1024);
    if (j.contains("flash") && !j.at("flash").is_boolean())
        throw std::invalid_argument("expected boolean");
    c.flash = j.value("flash", false);
    if (j.contains("hip_argmax") && !j.at("hip_argmax").is_boolean())
        throw std::invalid_argument("expected boolean");
    c.hip_argmax = j.value("hip_argmax", false);
    c.validate();
    return c;
}
const Profile& Runner::profile(const Control& ctl) {
    if (!profile_) {
        const auto t = Clock::now();
        profile_ = calibrate(backend_, 3, ctl);
        calibration_ms_ = elapsed_ms(t);
    }
    return *profile_;
}
Json Runner::metadata() const {
    auto& l = backend_.limits();
    Json j = {{"threads", l.threads},
              {"gpu_layers", l.gpu_layers},
              {"context", l.context},
              {"batch", l.batch},
              {"sequences", l.sequences},
              {"flash", l.flash},
              {"kv_bytes_per_token", backend_.kv_bytes_per_token()},
              {"weights_bytes", backend_.weights_bytes()},
              {"vocab_size", backend_.vocab_size()},
              {"argmax", l.hip_argmax ? "hip"
                         : use_simd() ? "avx2"
                                      : "scalar"},
              {"calibration_ms", calibration_ms_}};
    if (profile_)
        j["profile"] = *profile_;
    return j;
}
Json Runner::run(const Task& task, Control ctl) {
    const auto start = Clock::now();
    ctl.deadline = std::min(ctl.deadline, start + std::chrono::milliseconds(task.timeout_ms));
    ctl.check();
    if (task.min_match != 2 &&
        (draft_ || task.mode != "hardware" || !task.gate || task.min_match < 2 || task.min_match > 8))
        throw std::invalid_argument("minimum match requires a gated n-gram hardware policy");
    if (backend_.limits().hip_argmax &&
        (draft_ || task.mode == "tree" || (task.mode == "fixed" && task.k > 8)))
        throw std::invalid_argument("hip_argmax accepts only linear n-gram with k <= 8 or baseline");
    Result result;
    if (task.mode == "baseline")
        result = baseline(backend_, task.request, ctl);
    else {
        NGram ngram(task.indexed);
        DraftGenerator& generator = draft_ ? *draft_ : static_cast<DraftGenerator&>(ngram);
        if (task.mode == "fixed" || task.mode == "tree") {
            Fixed f(task.k);
            result = speculative(backend_, task.request, generator, f, ctl,
                                 task.mode == "tree" ? task.width : 1);
        } else {
            auto mode = strategy(task.mode);
            Tuning tuning;
            tuning.gate = task.gate;
            tuning.min_match = task.min_match;
            Adaptive policy(mode, mode == Strategy::Hardware ? profile(ctl) : Profile{}, tuning);
            result = speculative(backend_, task.request, generator, policy, ctl);
        }
    }
    double wall = elapsed_ms(start);
    auto out = report(result, task);
    out["draft"] = task.mode == "baseline"    ? "none"
                   : !draft_                  ? "ngram"
                   : draft_->needs_features() ? "dflash2"
                                              : "auxiliary";
    out["runtime"] = metadata();
    out["metrics"]["request_ms"] = wall;
    return out;
}
Json replay(const Json& j) {
    const auto mode = strategy(j.at("mode").get<std::string>());
    Profile p{};
    if (j.contains("schema"))
        integer(j, "schema", 0, 2, 2);
    if (mode == Strategy::Hardware) {
        const auto& v = j.at("runtime").at("profile");
        // JSON 的数字可以超过 int，先检查范围再进入结构体，防止窄化后看起来合法。
        for (auto name : {"short_ctx", "long_ctx", "threads", "gpu_layers"})
            integer(v, name, 0, 0, 131072);
        for (auto name : {"short_ms", "long_ms"}) {
            const auto& costs = v.at(name);
            if (!costs.is_array() || costs.size() != actions.size() ||
                !std::ranges::all_of(costs, [](const auto& x) { return x.is_number(); }))
                throw std::invalid_argument("invalid calibration shape");
        }
        // 字节数是 int64_t。拒绝浮点数与大于 INT64_MAX 的无符号数，不能依赖隐式窄化。
        for (auto name : {"kv_bytes", "weight_bytes"}) {
            const auto& value = v.at(name);
            if (!value.is_number_integer() ||
                (!value.is_number_unsigned() && value.get<int64_t>() < 0) ||
                value.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
                throw std::invalid_argument("invalid calibration byte count");
        }
        p = v.get<Profile>();
    }
    Tuning tuning;
    tuning.gate = j.value("gate", false);
    // 早期 schema 中无 min_match，使用原始的双项后缀下限。
    tuning.min_match = integer(j, "min_match", 2, 2, 8);
    if (tuning.min_match != 2 && j.value("draft", "") != "ngram")
        throw std::invalid_argument("invalid match filter for draft type");
    Adaptive policy(mode, p, tuning);
    size_t n = 0;
    if (!j.at("trace").is_array() || j.at("trace").size() > 131072)
        throw std::invalid_argument("trace must be an array");
    const auto& trace = j.at("trace");
    const int prompt = integer(j, "prompt_tokens", 0, 1, 131071);
    const int generated = integer(j, "generated", 0, 1, 131072);
    const auto stop = j.value("stop", "");
    if (!prompt || !generated || prompt + generated > 131072 ||
        (stop != "eos" && stop != "length" && stop != "context") || !j.at("ids").is_array() ||
        j.at("ids").size() != static_cast<size_t>(generated))
        throw std::invalid_argument("invalid trace total");
    const auto vocab = integer(j.at("runtime"), "vocab_size", 0, 1, std::numeric_limits<int>::max());
    for (const auto& id : j.at("ids"))
        if (!id.is_number_integer() || id < 0 || id >= vocab)
            throw std::invalid_argument("token outside trace vocabulary");
    // 第一项由 prefill 产生。后续 context 必须加上上轮 emitted，剩余预算同步递减。
    int produced = 1, remaining = -1;
    for (const auto& point : trace) {
        auto normalized = point;
        if (!j.contains("schema") && !point.contains("candidate"))
            normalized["candidate"] = point.at("proposed");
        for (auto name : {"context", "remaining", "requested", "candidate", "proposed", "rows", "match",
                          "accepted", "emitted"})
            integer(normalized, name, 0, 0, 131072);
        const auto r = normalized.get<Round>();
        const bool last = n + 1 == trace.size();
        const bool ends_in_draft = last && stop == "eos" && r.emitted == r.accepted;
        if (r.context != prompt + produced || (n && r.remaining != remaining) || r.remaining < 1 ||
            r.context + r.remaining > 131072 || r.candidate > r.requested ||
            r.candidate >= r.remaining || r.proposed > r.candidate || r.rows != 1 + r.proposed ||
            r.emitted > r.remaining || r.accepted > r.proposed || r.emitted < 1 ||
            (ends_in_draft
                 ? r.rejected
                 : (r.emitted != r.accepted + 1 || r.rejected != (r.accepted < r.proposed))) ||
            !std::isfinite(r.free_ratio) || r.free_ratio < -1 || r.free_ratio > 1)
            throw std::invalid_argument("invalid trace row");
        remaining = r.remaining - r.emitted;
        produced += r.emitted;
        auto d = policy.decide({r.context, r.remaining, r.free_ratio});
        if (d.k != r.requested || d.reason != r.reason || policy.limit(r) != r.proposed)
            throw std::invalid_argument("policy divergence at " + std::to_string(n));
        policy.observe(r);
        ++n;
    }
    if (produced != generated || (n && stop != "eos" && remaining != 0))
        throw std::invalid_argument("truncated trace");
    return {{"ok", true}, {"verified_rounds", n}};
}
Json error_report(const std::exception& e) {
    std::string code = "engine";
    if (const auto* i = dynamic_cast<const Interrupted*>(&e))
        code = i->expired ? "timeout" : "cancelled";
    else if (dynamic_cast<const std::invalid_argument*>(&e) || dynamic_cast<const Json::exception*>(&e))
        code = "invalid";
    else if (dynamic_cast<const std::length_error*>(&e))
        code = "context";
    else if (dynamic_cast<const std::bad_alloc*>(&e))
        code = "resource";
    return {{"ok", false}, {"error", code}, {"detail", e.what()}};
}
std::string serialize(const Json& j) {
    // 被长度上限截断的字节级 token 可能只含一个中文字符的前半。仅显示文本替换
    // 非法尾字节；权威对照始终使用原始 ID，不按渲染后的文本比较。
    return j.dump(-1, ' ', false, Json::error_handler_t::replace);
}
} // namespace aspec

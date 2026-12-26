// 第 123 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/123
// 命令行、配置和 JSONL 共用 Runner 与一套权重。按行顺序执行，不保留前一条请求的逻辑状态。
// 每行独立处理解析错误。--replay 只消费策略观测，离线核验时无需模型或 GPU。
// 验证　build/release/aspec --mode baseline --prompt Hello --max-tokens 3 --stream
#include "adaptivespec/learned.hpp"
#include "adaptivespec/runtime.hpp"
#include <fstream>
#include <iostream>
using namespace aspec;
namespace {
struct Args {
    std::string draft_path, dflash_path;
    std::string model = "models/Qwen3-0.6B-Q8_0.gguf";
    Json limits = Json::object(), task = Json::object();
    bool lines = false, replaying = false, stream = false, calibrate = false, tokenize = false;
};
Args parse(int argc, char** argv) {
    Args args;
    std::vector<std::pair<std::string, std::string>> options;
    for (int i = 1; i < argc; i++) {
        std::string key = argv[i];
        if (key == "--jsonl")
            args.lines = true;
        else if (key == "--stream")
            args.stream = true;
        else if (key == "--tokenize")
            args.tokenize = true;
        else if (key == "--replay")
            args.replaying = true;
        else if (key == "--calibrate")
            args.calibrate = true;
        else if (key == "--trace" || key == "--flash" || key == "--scan" || key == "--hip-argmax" ||
                 key == "--no-gate")
            options.emplace_back(key, "");
        else if (key == "--help") {
            std::cout
                << "aspec [--config FILE] [--model GGUF] [--draft-model GGUF | --dflash2 GGUF] "
                   "--prompt TEXT [--mode "
                   "baseline|fixed|acceptance|cost|hardware|tree]\n"
                   "  --max-tokens N --k N --width N --threads N --context N --batch N --sequences N "
                   "--gpu-layers N --hip-argmax --timeout-ms N\n"
                   "  --trace --stream --tokenize --flash --scan --no-gate --min-match 2..8 "
                   "--calibrate --jsonl (stdin) "
                   "--replay "
                   "(stdin)\n";
            std::exit(0);
        } else {
            if (++i == argc)
                throw std::invalid_argument("missing value for " + key);
            if (key == "--config") {
                Json j = Json::parse(std::ifstream(argv[i]));
                if (!j.is_object())
                    throw std::invalid_argument("config must be an object");
                for (const auto& [k, _] : j.items())
                    if (k != "model" && k != "limits" && k != "request")
                        throw std::invalid_argument("unknown config field " + k);
                args.model = j.value("model", args.model);
                args.limits = j.value("limits", Json::object());
                args.task = j.value("request", Json::object());
                if (!args.task.is_object())
                    throw std::invalid_argument("request defaults must be an object");
            } else
                options.emplace_back(key, argv[i]);
        }
    }
    for (auto& [key, value] : options) {
        if (key == "--model")
            args.model = value;
        else if (key == "--draft-model")
            args.draft_path = value;
        else if (key == "--dflash2")
            args.dflash_path = value;
        else if (key == "--trace")
            args.task["trace"] = true;
        else if (key == "--no-gate")
            args.task["gate"] = false;
        else if (key == "--scan")
            args.task["indexed"] = false;
        else if (key == "--hip-argmax")
            args.limits["hip_argmax"] = true;
        else if (key == "--flash")
            args.limits["flash"] = true;
        else if (key == "--mode" || key == "--prompt")
            args.task[key.substr(2)] = value;
        else if (key == "--threads" || key == "--batch" || key == "--context" ||
                 key == "--gpu-layers" || key == "--sequences")
            args.limits[key == "--gpu-layers" ? "gpu_layers" : key.substr(2)] = Json::parse(value);
        else if (key == "--min-match")
            args.task["min_match"] = Json::parse(value);
        else if (key == "--width")
            args.task["width"] = Json::parse(value);
        else if (key == "--max-tokens" || key == "--k" || key == "--timeout-ms")
            args.task[key == "--k"            ? "k"
                      : key == "--timeout-ms" ? "timeout_ms"
                                              : "max_tokens"] = Json::parse(value);
        else
            throw std::invalid_argument("unrecognized option " + key);
    }
    if (args.tokenize && (args.replaying || args.stream || args.calibrate || !args.draft_path.empty() ||
                          !args.dflash_path.empty()))
        throw std::invalid_argument("tokenize cannot stream, calibrate, replay or load drafts");
    return args;
}
} // namespace
int main(int argc, char** argv) {
    try {
        const auto args = parse(argc, argv);
        std::unique_ptr<Backend> backend;
        std::unique_ptr<DraftGenerator> learned;
        std::unique_ptr<Runner> runner;
        if (!args.replaying) {
            auto c = parse_limits(args.limits);
            const auto start = Clock::now();
            if (c.hip_argmax && (!args.draft_path.empty() || !args.dflash_path.empty()))
                throw std::invalid_argument("hip_argmax cannot be combined with learned drafts");
            backend = load_model(args.model, c);
            if (!args.draft_path.empty() && !args.dflash_path.empty())
                throw std::invalid_argument("choose one draft model");
            if (!args.draft_path.empty())
                learned = auxiliary_model(*backend, args.draft_path);
            if (!args.dflash_path.empty())
                learned = dflash2_model(*backend, args.dflash_path);
            runner = std::make_unique<Runner>(*backend, learned.get());
            std::cerr << serialize({{"event", "loaded"},
                                    {"ms", elapsed_ms(start)},
                                    {"device", runner->metadata()}})
                      << '\n';
            if (args.calibrate) {
                runner->profile();
                std::cerr << serialize({{"event", "calibrated"}, {"device", runner->metadata()}})
                          << '\n';
            }
        }
        auto handle = [&](const Json& input) {
            if (args.replaying)
                return replay(input);
            auto merged = args.task;
            merged.update(input);
            auto task = parse_task(merged);
            if (args.tokenize) {
                // 复核原实验输入与 n-gram 轨迹。不调用目标前向，KV 必须保持为空。
                auto ids = backend->tokenize(task.request.prompt);
                return Json{{"ok", true}, {"tokens", ids.size()}, {"ids", std::move(ids)}};
            }
            if (args.stream)
                task.request.emit = [](Token id) {
                    std::cout << serialize({{"event", "token"}, {"id", id}}) << std::endl;
                };
            return runner->run(task);
        };
        if (args.lines || args.replaying) {
            std::string s;
            bool errors = false;
            while (std::getline(std::cin, s)) {
                try {
                    auto j = Json::parse(s);
                    if (!j.is_object())
                        throw std::invalid_argument("expected one object per line");
                    std::cout << serialize(handle(j)) << std::endl;
                } catch (const std::exception& e) {
                    std::cout << serialize(error_report(e)) << std::endl;
                    errors = true;
                }
            }
            return errors ? 2 : 0;
        }
        std::cout << serialize(handle(Json::object())) << std::endl;
    } catch (const std::exception& e) {
        std::cerr << serialize(error_report(e)) << '\n';
        return 1;
    }
}

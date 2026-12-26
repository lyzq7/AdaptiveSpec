#include "adaptivespec/batching.hpp"
#include "adaptivespec/runtime.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <numeric>

using namespace aspec;
int main() {
    try {
        auto b = load_model("models/Qwen3-0.6B-Q8_0.gguf",
                            {2048, 128, 4, 8, std::getenv("ASPEC_TEST_GPU") ? 99 : 0});
        std::string system;
        for (int i = 0; i < 9; ++i)
            system +=
                "Use only the supplied notes. Keep the answer brief and cite the relevant line.\n";
        std::vector<Request> jobs{{system + "Explain a queue.", 12},
                                  {system + "Explain a stack.", 22},
                                  {"Two plus two is", 8},
                                  {system + "Explain a tree.", 14},
                                  {system + "Explain a tree.", 14},
                                  {system + "Explain storage.", 20},
                                  {"一二三四五，", 17},
                                  {system + "What is a heap?", 8}};
        std::vector<Arrival> input;
        for (size_t i = 0; i < jobs.size(); ++i)
            input.push_back({jobs[i], static_cast<int>(i / 2)});
        std::vector<Result> refs;
        for (auto& req : jobs)
            refs.push_back(baseline(*b, req));
        const uint64_t per = b->kv_bytes_per_token();
        auto once = [&](std::string_view name, int trial) {
            BatchResult r;
            const auto t = Clock::now();
            if (name == "serial") {
                auto start = b->stats();
                for (auto& req : jobs) {
                    auto x = baseline(*b, req);
                    r.sequences.push_back({x.ids, x.stop, x.prompt_tokens});
                }
                r.work = b->stats() - start;
            } else if (name == "prefix")
                r = prefix_series(*b, jobs);
            else
                r = continuous(*b, input, {4, 32, per * (name == "limited" ? 384 : 1536)});
            const auto ms = elapsed_ms(t);
            int reused = 0, generated = 0;
            Json seq = Json::array();
            for (size_t i = 0; i < refs.size(); ++i) {
                const auto& s = r.sequences.at(i);
                if (s.ids != refs[i].ids || s.stop != refs[i].stop) {
                    std::cerr << serialize({{"mode", name},
                                            {"index", i},
                                            {"expected", refs[i].ids},
                                            {"actual", s.ids}})
                              << '\n';
                    throw std::runtime_error("batch mismatch: " + std::string(name) + "/" +
                                             std::to_string(i));
                }
                reused += s.reused;
                generated += static_cast<int>(s.ids.size());
                seq.push_back({{"first_step", s.first_step},
                               {"last_step", s.last_step},
                               {"reused", s.reused},
                               {"ids", s.ids},
                               {"stop", s.stop},
                               {"prompt_tokens", s.prompt_tokens}});
            }
            for (int i = 0; i < 4; ++i)
                if (b->past(i))
                    throw std::runtime_error("KV leaked");
            if (trial >= 0)
                std::cout << serialize({{"mode", name},
                                        {"trial", trial},
                                        {"latency_ms", ms},
                                        {"tokens", generated},
                                        {"calls", r.work.calls},
                                        {"rows", r.work.rows},
                                        {"reused", reused},
                                        {"peak_active", r.max_live},
                                        {"joined", r.joined},
                                        {"mixed", r.mixed_steps},
                                        {"shared_steps", r.shared_steps},
                                        {"reserved_bytes", r.peak_reserved * per},
                                        {"peak_kv_bytes", r.peak_computed * per},
                                        {"requests", seq}})
                          << std::endl;
        };
        std::vector<std::string> modes{"serial", "prefix", "limited", "continuous"};
        for (int trial = -1; trial < 4; ++trial) {
            for (auto& name : modes)
                once(name, trial);
            std::rotate(modes.begin(), modes.begin() + 1, modes.end());
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

// 把可读的剩余字节换成无量纲比例。读取一次只扫描小型系统文件，局部流按作用域关闭，可独立并发读取。
// Handbook 第 71 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/71
// 验证　build/debug/unit_tests --gtest_filter=Spec.RandomRequestsAgainstBaseline
#include "adaptivespec/policy.hpp"
#include <algorithm>
#include <fstream>
#include <sstream>

namespace aspec {
// WSL 来宾可用内存，另取 cgroup v2 上限以防容器的 MemAvailable 高估。
// 只采样，不从 GPU 名字推断压力；不可读时由策略按未知值处理。
double memory_fraction() {
    std::ifstream in("/proc/meminfo");
    std::string line;
    double total = 0, avail = -1;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string key;
        row >> key;
        if (key == "MemTotal:")
            row >> total;
        if (key == "MemAvailable:")
            row >> avail;
        if (total > 0 && avail >= 0)
            break;
    }
    double fraction = (total > 0 && avail >= 0) ? std::min(1.0, avail / total) : -1;
    double limit = 0, used = 0;
    if (std::ifstream("/sys/fs/cgroup/memory.max") >> limit && limit > 0 &&
        std::ifstream("/sys/fs/cgroup/memory.current") >> used) {
        double bound = std::clamp(1 - used / limit, 0.0, 1.0);
        fraction = fraction < 0 ? bound : std::min(fraction, bound);
    }
    return fraction;
}
} // namespace aspec

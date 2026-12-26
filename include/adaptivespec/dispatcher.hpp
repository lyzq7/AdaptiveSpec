#pragma once
#include "adaptivespec/runtime.hpp"
#include <condition_variable>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
namespace aspec {
struct Ticket {
    uint64_t serial;
    std::future<Json> result;
};
bool valid_id(std::string_view id);

// 第 74–82、123、126 讲，见 https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/78
// 多个连接线程把值对象放入有界 FIFO；只有 worker 能调用外部 Runner，后者须活得更久。
// 一把锁保护队列、运行中请求和统计，前向期间不持锁。计时线程只处理尚未运行的超时，
// 活动请求的截止时间由 Control 传入后端。等待线程用 future 接收唯一的完成通知。
// 等待队列最多 capacity 个，加上运行中的一个。入队查重与任意取消 O(capacity)。
// 选择线性查找是因为队列上限很小，避免维护多份索引。运行 build/debug/unit_tests
// --gtest_filter=Dispatcher.* 可观察每个终态；HTTP 端到端见 tests/integration/http_test.py。
class Dispatcher {
  public:
    Dispatcher(Runner&, size_t capacity);
    ~Dispatcher();
    Dispatcher(const Dispatcher&) = delete;
    Dispatcher& operator=(const Dispatcher&) = delete;
    Ticket submit(std::string id, Task task);
    // 显式取消使用 ID；断连附带 serial，防止过期的连接误取消同 ID 的新请求。
    bool cancel(std::string_view id, uint64_t serial = 0);
    Json metrics() const;
    void close();

  private:
    struct Job;
    using Ptr = std::shared_ptr<Job>;
    Runner& runner_;
    const size_t capacity_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Ptr> queue_;
    Ptr running_;
    bool closed_ = false;
    uint64_t submitted_ = 0, completed_ = 0, failed_ = 0, cancelled_ = 0, expired_ = 0, busy_ = 0,
             duplicates_ = 0, invalid_ = 0, generated_ = 0, high_water_ = 0;
    double queue_ms_ = 0, service_ms_ = 0;
    std::jthread worker_, timer_;
    void loop();
    void expire();
    void finish(const Ptr&, Json);
};
} // namespace aspec

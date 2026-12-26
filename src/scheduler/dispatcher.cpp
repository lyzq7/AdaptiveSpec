// 任务在队列、worker 和取消者之间共享。只有 worker 触碰模型，其他线程只在互斥锁内改变调度状态。
// 容量为 Q 时，查重和取消最坏 O(Q)，至多 Q+1 个已准入任务。close 必须使每个已准入的 future 完成。
// Handbook 第 81 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/81
// 验证　build/debug/unit_tests --gtest_filter=Dispatcher.ParallelClientsIsolated
#include "adaptivespec/dispatcher.hpp"
#include <algorithm>

namespace aspec {
namespace {
Json failure(std::string_view code) {
    return {{"ok", false}, {"error", code}};
}
} // namespace
bool valid_id(std::string_view id) {
    return !id.empty() && id.size() <= 64 && std::ranges::all_of(id, [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
               c == '_';
    });
}
struct Dispatcher::Job {
    std::string id;
    Task task;
    uint64_t serial = 0;
    std::promise<Json> promise;
    std::stop_source stop;
    Clock::time_point enqueued = Clock::now(), started{}, deadline{};
    bool cancelled = false;
};
Dispatcher::Dispatcher(Runner& runner, size_t capacity) : runner_(runner), capacity_(capacity) {
    if (!capacity || capacity > 1024)
        throw std::invalid_argument("invalid queue capacity");
    worker_ = std::jthread([this] { loop(); });
    try {
        timer_ = std::jthread([this] { expire(); });
    } catch (...) {
        close();
        throw;
    }
}
Dispatcher::~Dispatcher() {
    close();
    // 先回收线程再销毁队列和锁；owner 随后才能销毁 Runner 和模型。
    timer_.join();
    worker_.join();
}
Ticket Dispatcher::submit(std::string id, Task task) {
    auto job = std::make_shared<Job>();
    auto future = job->promise.get_future();
    job->id = std::move(id);
    job->task = std::move(task);
    job->deadline = job->enqueued + std::chrono::milliseconds(job->task.timeout_ms);
    std::lock_guard lock(mutex_);
    auto reject = [&](std::string_view code) {
        job->promise.set_value(failure(code));
        return Ticket{0, std::move(future)};
    };
    if (closed_)
        return reject("closed");
    if (!valid_id(job->id) || job->task.request.emit || job->task.timeout_ms < 1) {
        ++invalid_;
        return reject("invalid");
    }
    if ((running_ && running_->id == job->id) ||
        std::ranges::any_of(queue_, [&](const Ptr& p) { return p->id == job->id; })) {
        ++duplicates_;
        return reject("duplicate");
    }
    if (queue_.size() >= capacity_) {
        ++busy_;
        return reject("busy");
    }
    queue_.push_back(job);
    job->serial = ++submitted_;
    high_water_ = std::max<uint64_t>(high_water_, queue_.size());
    changed_.notify_all();
    return {job->serial, std::move(future)};
}
void Dispatcher::finish(const Ptr& job, Json result) {
    // 只在持锁状态调用。出队与取消都可能临近截止时间，统一在此完成终态转换。
    const auto now = Clock::now();
    if (job->cancelled)
        result = failure("cancelled");
    else if (now >= job->deadline)
        result = failure("timeout");
    const auto started = job->started == Clock::time_point{} ? now : job->started;
    auto ms = [](auto t) { return std::chrono::duration<double, std::milli>(t).count(); };
    const auto waiting = ms(started - job->enqueued), service = ms(now - started);
    queue_ms_ += waiting;
    service_ms_ += service;
    result["id"] = job->id;
    result["serial"] = job->serial;
    result["queue_ms"] = waiting;
    result["service_ms"] = service;
    if (result.at("ok") == true) {
        ++completed_;
        generated_ += result.at("generated").get<uint64_t>();
    } else if (result.at("error") == "timeout")
        ++expired_;
    else if (result.at("error") == "cancelled")
        ++cancelled_;
    else
        ++failed_;
    job->promise.set_value(std::move(result));
}
void Dispatcher::loop() {
    for (;;) {
        Ptr job;
        {
            std::unique_lock lock(mutex_);
            changed_.wait(lock, [&] { return closed_ || !queue_.empty(); });
            if (closed_)
                return;
            running_ = job = queue_.front();
            queue_.pop_front();
            job->started = Clock::now();
            changed_.notify_all();
        }
        Json result;
        try {
            result = runner_.run(job->task, {job->stop.get_token(), job->deadline});
        } catch (const std::exception& e) {
            result = error_report(e);
        } catch (...) {
            result = failure("engine");
        }
        std::lock_guard lock(mutex_);
        finish(job, std::move(result));
        running_.reset();
    }
}
void Dispatcher::expire() {
    std::unique_lock lock(mutex_);
    while (!closed_) {
        auto earliest = Clock::time_point::max();
        const auto now = Clock::now();
        for (auto it = queue_.begin(); it != queue_.end();) {
            if ((*it)->deadline <= now) {
                finish(*it, failure("timeout"));
                it = queue_.erase(it);
            } else {
                earliest = std::min(earliest, (*it)->deadline);
                ++it;
            }
        }
        // 即使头部任务很长，也按队列中最早的 deadline 唤醒，避免超时请求占住槽位。
        if (queue_.empty())
            changed_.wait(lock);
        else
            changed_.wait_until(lock, earliest);
    }
}
bool Dispatcher::cancel(std::string_view id, uint64_t serial) {
    Ptr active;
    {
        std::lock_guard lock(mutex_);
        auto matches = [&](const Ptr& p) {
            return p && p->id == id && (!serial || p->serial == serial);
        };
        if (matches(running_)) {
            if (running_->cancelled || Clock::now() >= running_->deadline)
                return false;
            active = running_;
            active->cancelled = true;
        } else {
            auto it = std::ranges::find_if(queue_, matches);
            if (it == queue_.end())
                return false;
            bool live = Clock::now() < (*it)->deadline;
            (*it)->cancelled = live;
            finish(*it, failure(live ? "cancelled" : "timeout"));
            queue_.erase(it);
            changed_.notify_all();
            return live;
        }
    }
    // request_stop 可能同步执行回调，不能在持有队列锁时调用。
    active->stop.request_stop();
    return true;
}
void Dispatcher::close() {
    Ptr active;
    {
        std::lock_guard lock(mutex_);
        if (closed_)
            return;
        closed_ = true;
        for (auto& job : queue_) {
            job->cancelled = Clock::now() < job->deadline;
            finish(job, failure("cancelled"));
        }
        queue_.clear();
        active = running_;
        if (active)
            active->cancelled = active->cancelled || Clock::now() < active->deadline;
        changed_.notify_all();
    }
    if (active)
        active->stop.request_stop();
}
Json Dispatcher::metrics() const {
    std::lock_guard lock(mutex_);
    return {
        {"submitted", submitted_},   {"completed", completed_},     {"failed", failed_},
        {"cancelled", cancelled_},   {"timeouts", expired_},        {"busy", busy_},
        {"duplicates", duplicates_}, {"invalid", invalid_},         {"tokens", generated_},
        {"depth", queue_.size()},    {"active", running_ ? 1 : 0},  {"capacity", capacity_},
        {"high_water", high_water_}, {"queue_ms_total", queue_ms_}, {"service_ms_total", service_ms_},
        {"closed", closed_}};
}
} // namespace aspec

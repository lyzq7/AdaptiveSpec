#include "adaptivespec/dispatcher.hpp"
#include "../fake.hpp"
#include <atomic>
#include <barrier>
#include <gtest/gtest.h>
#include <latch>

using namespace aspec;
using namespace std::chrono_literals;
namespace {
Task request(int ms = 5000, std::string prompt = "abc") {
    return parse_task({{"prompt", prompt}, {"max_tokens", 8}, {"timeout_ms", ms}});
}
// 人工阻塞一次真实调用点，不依赖“先 sleep 若干毫秒就一定已出队”的时序假设。
struct Gate {
    std::promise<void> entered, release;
    std::future<void> ready = entered.get_future();
    std::shared_future<void> released = release.get_future();
    std::atomic<bool> first{true};
    explicit Gate(Fake& b) {
        b.hook = [this] {
            if (first.exchange(false)) {
                entered.set_value();
                released.wait_for(5s);
            }
        };
    }
};
} // namespace
TEST(Dispatcher, BoundsAndValidation) {
    Fake b;
    Runner r(b);
    EXPECT_THROW(Dispatcher(r, 0), std::invalid_argument);
    EXPECT_THROW(Dispatcher(r, 1025), std::invalid_argument);
    Dispatcher d(r, 2);
    for (const auto& id :
         std::vector<std::string>{"", "bad id", "../wrong", "字", std::string(65, 'a')}) {
        EXPECT_FALSE(valid_id(id));
        auto t = d.submit(id, request());
        EXPECT_EQ(t.serial, 0u);
        EXPECT_EQ(t.result.get().at("error"), "invalid");
    }
    EXPECT_TRUE(valid_id("a-b_C123"));
    Task callback = request();
    callback.request.emit = [](Token) {};
    EXPECT_EQ(d.submit("x", callback).result.get()["error"], "invalid");
    EXPECT_FALSE(d.cancel("x"));
    d.close();
    d.close();
    EXPECT_EQ(d.submit("valid", request()).result.get()["error"], "closed");
}
TEST(Dispatcher, DeadlinesDoNotWaitForHead) {
    Fake b;
    Gate gate(b);
    Runner r(b);
    Dispatcher d(r, 2);
    auto a = d.submit("a", request());
    ASSERT_EQ(gate.ready.wait_for(1s), std::future_status::ready);
    auto b1 = d.submit("b", request());
    EXPECT_EQ(d.submit("a", request()).result.get()["error"], "duplicate");
    EXPECT_EQ(d.submit("b", request()).result.get()["error"], "duplicate");
    auto c = d.submit("c", request(40));
    EXPECT_EQ(d.submit("d", request()).result.get()["error"], "busy");
    EXPECT_EQ(c.result.wait_for(1s), std::future_status::ready);
    EXPECT_EQ(c.result.get()["error"], "timeout");
    EXPECT_EQ(d.metrics()["depth"], 1);
    EXPECT_TRUE(d.cancel("b"));
    EXPECT_EQ(b1.result.get()["error"], "cancelled");
    auto b2 = d.submit("b", request());
    EXPECT_FALSE(d.cancel("b", b1.serial));
    EXPECT_TRUE(d.cancel("a", a.serial));
    EXPECT_FALSE(d.cancel("a"));
    gate.release.set_value();
    EXPECT_EQ(a.result.get()["error"], "cancelled");
    EXPECT_EQ(b2.result.get()["ok"], true);
    auto m = d.metrics();
    EXPECT_EQ(m["completed"], 1);
    EXPECT_EQ(m["high_water"], 2);
    EXPECT_EQ(m["timeouts"], 1);
    EXPECT_EQ(m["cancelled"], 2);
    EXPECT_EQ(m["busy"], 1);
    EXPECT_EQ(m["duplicates"], 2);
    EXPECT_EQ(m["tokens"], 8);
    EXPECT_EQ(b.past(), 0);
}
TEST(Dispatcher, ActiveTimeoutAndRecovery) {
    Fake b;
    Gate gate(b);
    Runner r(b);
    Dispatcher d(r, 3);
    auto a = d.submit("timeout", request(60));
    ASSERT_EQ(gate.ready.wait_for(1s), std::future_status::ready);
    auto queued = d.submit("expired", request(80));
    auto next = d.submit("next", request());
    EXPECT_EQ(queued.result.get()["error"], "timeout");
    EXPECT_FALSE(d.cancel("timeout"));
    gate.release.set_value();
    EXPECT_EQ(a.result.get()["error"], "timeout");
    EXPECT_EQ(next.result.get()["ok"], true);
    EXPECT_EQ(d.metrics()["timeouts"], 2);
}
TEST(Dispatcher, CloseCompletesEveryPromise) {
    Fake b;
    Gate gate(b);
    Runner r(b);
    Dispatcher d(r, 4);
    auto first = d.submit("one", request());
    ASSERT_EQ(gate.ready.wait_for(1s), std::future_status::ready);
    auto queued = d.submit("two", request());
    d.close();
    EXPECT_EQ(queued.result.get()["error"], "cancelled");
    gate.release.set_value();
    EXPECT_EQ(first.result.get()["error"], "cancelled");
    EXPECT_EQ(d.metrics()["cancelled"], 2);
    EXPECT_EQ(d.metrics()["closed"], true);
}
TEST(Dispatcher, FaultContainment) {
    Fake b;
    b.fail_call = 1;
    Runner r(b);
    Dispatcher d(r, 4);
    EXPECT_EQ(d.submit("one", request()).result.get()["error"], "engine");
    EXPECT_EQ(d.submit("two", request(5000, std::string(128, 'z'))).result.get()["error"], "context");
    EXPECT_EQ(d.submit("one", request()).result.get()["ok"], true);
    EXPECT_EQ(d.metrics()["failed"], 2);
    EXPECT_EQ(b.past(), 0);
}
TEST(Dispatcher, ParallelClientsIsolated) {
    Fake b;
    Runner r(b);
    Dispatcher d(r, 32);
    constexpr int N = 12;
    std::barrier begin(N);
    std::vector<std::jthread> clients;
    std::atomic<bool> done{false};
    std::jthread observer([&] {
        while (!done) {
            auto m = d.metrics();
            uint64_t sum = 0;
            for (auto key : {"depth", "active", "cancelled", "completed", "failed", "timeouts"})
                sum += m[key].get<uint64_t>();
            EXPECT_EQ(m["submitted"], sum);
            std::this_thread::yield();
        }
    });
    for (int i = 0; i < N; i++)
        clients.emplace_back([&, i] {
            Fake other;
            begin.arrive_and_wait();
            for (int j = 0; j < 40; j++) {
                auto t = request(30000, "client-" + std::to_string(i) + "-" + std::to_string(j));
                if (j % 3 == 0)
                    t.mode = "cost";
                if (j % 3 == 1)
                    t.mode = "tree";
                auto ref = baseline(other, t.request);
                auto ticket = d.submit("client_" + std::to_string(i), std::move(t));
                auto result = ticket.result.get();
                EXPECT_EQ(result["ids"], ref.ids);
                EXPECT_EQ(result["stop"], ref.stop);
            }
        });
    clients.clear();
    done = true;
    observer.join();
    EXPECT_EQ(d.metrics()["completed"], 40 * N);
    EXPECT_EQ(d.metrics()["failed"], 0);
    EXPECT_EQ(b.past(), 0);
}

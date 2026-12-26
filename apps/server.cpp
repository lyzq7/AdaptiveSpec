// 第 81 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/81
// 每个连接线程只解析有大小上限的 JSON，把值对象交给 Dispatcher 后等候唯一的终态。
// 处理和序列化的成本随请求和输出字节增长。服务对象先于队列析构，最后释放 Runner 和模型。
// 本机验证　python3 tests/integration/http_test.py --build build/release --count 28
#include "adaptivespec/dispatcher.hpp"
#include <csignal>
#include <fstream>
#include <httplib.h>
#include <iostream>
#include <pthread.h>
#include <set>
#include <syncstream>
using namespace aspec;
using namespace std::chrono_literals;

namespace {
struct Config {
    std::string model;
    Limits limits;
    int port, queue, max_output, body_bytes;
    bool calibrate;
};
Config configure(int argc, char** argv) {
    std::string path = "configs/server.json";
    int port = -1;
    bool calibrate = false;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help") {
            std::cout
                << "aspec_server [--config configs/server.json] [--port 0..65535] [--calibrate]\n";
            std::exit(0);
        }
        if (flag == "--calibrate") {
            calibrate = true;
            continue;
        }
        if (++i == argc)
            throw std::invalid_argument("missing option value");
        if (flag == "--config")
            path = argv[i];
        else if (flag == "--port")
            port = integer({{"port", Json::parse(argv[i])}}, "port", 0, 0, 65535);
        else
            throw std::invalid_argument("unknown server option");
    }
    auto j = Json::parse(std::ifstream(path));
    const std::set<std::string> allowed{"model", "limits", "port", "queue", "max_output", "body_bytes"};
    for (auto& [k, v] : j.items())
        if (!allowed.contains(k))
            throw std::invalid_argument("unknown server key");
    Config cfg{j.at("model").get<std::string>(),
               parse_limits(j.at("limits")),
               integer(j, "port", 8080, 0, 65535),
               integer(j, "queue", 4, 1, 8),
               integer(j, "max_output", 256, 1, 4096),
               integer(j, "body_bytes", 32768, 256, 1048576),
               calibrate};
    if (port != -1)
        cfg.port = port;
    if (cfg.max_output > cfg.limits.context)
        throw std::invalid_argument("max_output > context");
    return cfg;
}
void log_line(const Json& obj) {
    std::osyncstream(std::cerr) << serialize(obj) << '\n';
}
Json failure(std::string_view code) {
    return {{"ok", false}, {"error", code}};
}
int status(const Json& j) {
    if (j.at("ok") == true)
        return 200;
    auto& e = j.at("error");
    if (e == "invalid")
        return 400;
    if (e == "context")
        return 422;
    if (e == "cancelled" || e == "duplicate")
        return 409;
    if (e == "timeout")
        return 504;
    if (e == "busy")
        return 429;
    if (e == "resource" || e == "closed")
        return 503;
    return 500;
}
void send(httplib::Response& res, const Json& j, int override_status = 0) {
    res.status = override_status ? override_status : status(j);
    res.set_header("Cache-Control", "no-store");
    res.set_content(serialize(j), "application/json; charset=utf-8");
}
Json payload(const std::string& body) {
    // 请求协议只有一层。尽早拒绝深层容器和重名字段，避免解析的值与客户端看到的不同。
    std::set<std::string> keys;
    return Json::parse(body, [&](int depth, Json::parse_event_t e, Json& node) {
        if (depth > 1 ||
            (e == Json::parse_event_t::key && !keys.insert(node.get<std::string>()).second))
            throw std::invalid_argument("nested or duplicate field");
        return true;
    });
}
void routes(httplib::Server& app, Dispatcher& dispatch, const Config& cfg, int port) {
    // 固定回环地址，拒绝跨站网页和非本地 Host；无认证，只适合本机受信任用户。
    app.set_pre_routing_handler([port](const auto& req, auto& res) {
        auto host = req.get_header_value("Host");
        auto suffix = ":" + std::to_string(port);
        if ((host != "127.0.0.1" + suffix && host != "localhost" + suffix &&
             !(port == 80 && (host == "localhost" || host == "127.0.0.1"))) ||
            req.has_header("Origin")) {
            send(res, failure("forbidden"), 403);
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    app.set_error_handler([](const httplib::Request&, httplib::Response& res) {
        if (res.body.empty())
            send(res, failure(res.status == 413 ? "payload" : "http"), res.status);
    });
    app.set_exception_handler(
        [](const auto&, auto& res, const std::exception_ptr&) { send(res, failure("engine"), 500); });
    app.Get("/health",
            [](const auto&, auto& res) { send(res, {{"ok", true}, {"scheduling", "serial_fifo"}}); });
    app.Get("/metrics", [&dispatch](const auto&, auto& res) { send(res, dispatch.metrics(), 200); });
    app.Delete(R"(/requests/([a-zA-Z0-9_-]{1,64}))", [&dispatch](const auto& req, auto& res) {
        if (dispatch.cancel(req.matches[1].str()))
            send(res, {{"ok", true}}, 202);
        else
            send(res, failure("not_found"), 404);
    });
    app.Post("/generate", [&dispatch, &cfg](const httplib::Request& req, httplib::Response& res) {
        const auto start = Clock::now();
        std::string id;
        Json out;
        try {
            const auto type = req.get_header_value("Content-Type");
            if (type.substr(0, type.find(';')) != "application/json") {
                send(res, failure("media_type"), 415);
                return;
            }
            auto j = payload(req.body);
            id = j.at("id").get<std::string>();
            if (!valid_id(id))
                throw std::invalid_argument("invalid id");
            j.erase("id");
            auto task = parse_task(j);
            if (task.request.max_tokens > cfg.max_output)
                throw std::length_error("output limit");
            auto ticket = dispatch.submit(id, std::move(task));
            while (ticket.result.wait_for(25ms) != std::future_status::ready) {
                if (req.is_connection_closed()) {
                    dispatch.cancel(id, ticket.serial);
                    break;
                }
            }
            out = ticket.result.get();
        } catch (const std::exception& e) {
            out = error_report(e);
        }
        // 解析错误的 what() 可能含原始输入。响应和日志只发稳定错误码，日志不记 prompt 或 ID。
        out.erase("detail");
        if (valid_id(id))
            out["id"] = id;
        send(res, out);
        log_line({{"event", "request"},
                  {"status", res.status},
                  {"serial", out.value("serial", uint64_t{})},
                  {"code", out.value("error", "ok")},
                  {"wall_ms", elapsed_ms(start)}});
    });
}
} // namespace

int main(int argc, char** argv) {
    try {
        // 在创建任何线程之前屏蔽信号，专用线程同步等待；异步信号处理器里不能加锁或销毁模型。
        sigset_t signals;
        sigemptyset(&signals);
        sigaddset(&signals, SIGINT);
        sigaddset(&signals, SIGTERM);
        if (pthread_sigmask(SIG_BLOCK, &signals, nullptr))
            throw std::runtime_error("signal mask");
        std::signal(SIGPIPE, SIG_IGN);
        auto cfg = configure(argc, argv);
        auto backend = load_model(cfg.model, cfg.limits);
        Runner runner(*backend);
        // 可选地把硬件标定移到开放端口之前。此时 Runner 尚未借给调度线程。
        // 否则第一条 hardware 请求会独占整个测量过程，后面的短请求也要等待。
        if (cfg.calibrate)
            runner.profile();
        const auto meta = runner.metadata();
        Dispatcher dispatch(runner, cfg.queue);
        httplib::Server app;
        // 连接池有独立上界，至少留三个线程处理取消与健康检查。模型队列满时立即 429。
        app.new_task_queue = [n = cfg.queue] { return new httplib::ThreadPool(n + 4, 32); };
        app.set_read_timeout(5s)
            .set_write_timeout(10s)
            .set_keep_alive_max_count(1)
            .set_payload_max_length(cfg.body_bytes);
        if (!cfg.port)
            cfg.port = app.bind_to_any_port("127.0.0.1");
        else if (!app.bind_to_port("127.0.0.1", cfg.port))
            throw std::runtime_error("cannot bind port");
        if (cfg.port <= 0)
            throw std::runtime_error("bind failed");
        routes(app, dispatch, cfg, cfg.port);
        std::jthread monitor([&](const std::stop_token& stop) {
            bool requested = false;
            while (!stop.stop_requested()) {
                const timespec interval{0, 50000000};
                if (sigtimedwait(&signals, nullptr, &interval) > 0)
                    requested = true;
                if (requested && app.is_running()) {
                    dispatch.close();
                    app.stop();
                    return;
                }
            }
        });
        log_line({{"event", "listening"},
                  {"address", "127.0.0.1"},
                  {"port", cfg.port},
                  {"queue", cfg.queue},
                  {"max_output", cfg.max_output},
                  {"device", meta}});
        const bool ok = app.listen_after_bind();
        dispatch.close();
        monitor.request_stop();
        monitor.join();
        log_line({{"event", "stopped"}, {"metrics", dispatch.metrics()}});
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        log_line(error_report(e));
        return 1;
    }
}

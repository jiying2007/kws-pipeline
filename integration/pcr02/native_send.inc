// Isolated linkage. No socket, connection service, cloud or real client object.
#include <queue>
#include <atomic>
namespace wsprobe {
using Bytes = std::vector<unsigned char>;
enum class GlobalState { WAITING, ACTIVE };
struct AiGlobalStateMachine {
    std::atomic<GlobalState> m_currentState{GlobalState::ACTIVE};
    bool canSendAudio() const;
    static AiGlobalStateMachine &getInstance() { static AiGlobalStateMachine sm; return sm; }
};
struct AiWebSocketClient {
    struct PendingSend { Bytes data; bool is_binary; };
    std::queue<PendingSend> m_sendQueue;
    std::mutex m_sendQueueMutex;
    std::atomic<bool> m_connected{true};
    bool m_wsi{true}, m_context{true};
    int sendBinary(const void *, size_t);
    bool bounded{};
    size_t refused{};
    int sendLimited(const void *, size_t);
    int sendText(const std::string &);
    void flushPendingSends();
    void flushUnlocked();
};
struct AiWebSocketManager {
    AiWebSocketClient m_client;
    int sendBinary(const void *, size_t);
    static AiWebSocketManager &getInstance() { static AiWebSocketManager manager; return manager; }
};
enum lws_write_protocol { LWS_WRITE_TEXT, LWS_WRITE_BINARY };
constexpr size_t LWS_PRE = 16;
constexpr auto kBinarySendStatsLogInterval = 30s;
static std::mutex control;
static std::condition_variable changed;
static bool ready, done, entered, released, failWrite;
static size_t peak;
static Bytes written;
static std::string order;
static void lws_cancel_service(bool) {
    std::lock_guard<std::mutex> lock(control);
    ready = true;
    changed.notify_all();
}
static void lws_callback_on_writable(bool) {}
static int lws_write(bool, unsigned char *data, size_t n, lws_write_protocol wp) {
    if (failWrite) return -1;
    if (!entered) {
        std::unique_lock<std::mutex> lock(control);
        entered = true;
        changed.notify_all();
        CHECK(changed.wait_for(lock, 5s, [] { return released; }));
    }
    order += wp == LWS_WRITE_BINARY ? 'B' : 'T';
    if (wp == LWS_WRITE_BINARY) written.insert(written.end(), data, data+n);
    return static_cast<int>(n);
}
#define WS_LOGE(...) ((void)0)
#define WS_LOGI(...) ((void)0)
#define AI_WS_LOG(...) ((void)0)
#include "send_functions.inc"
#undef AI_WS_LOG
#undef WS_LOGI
#undef WS_LOGE

static void flush(bool unlocked) {
    auto &client = AiWebSocketManager::getInstance().m_client;
    if (unlocked) client.flushUnlocked();
    else client.flushPendingSends();
}
static void check_contract(bool unlocked) {
    auto &client = AiWebSocketManager::getInstance().m_client;
    auto &state = AiGlobalStateMachine::getInstance().m_currentState;
    unsigned char data[] = {1,2};
    state = GlobalState::WAITING;
    onAudioCaptured(data, 2);
    CHECK(client.m_sendQueue.empty());
    state = GlobalState::ACTIVE;
    CHECK(!client.sendText("before"));
    onAudioCaptured(data, 2);
    data[0] = 3;
    CHECK(!client.sendText("after"));
    failWrite = true;
    flush(unlocked);
    CHECK(!client.m_connected && client.m_sendQueue.size() == 3 && written.empty());
    onAudioCaptured(data, 2);
    CHECK(client.m_sendQueue.size() == 3);
    // Model reconnect by toggling only the connection flag. Characterize
    // retained work, without claiming the full service reconnects this way.
    failWrite = false;
    client.m_connected = true;
    entered = true;
    flush(unlocked);
    CHECK(order == "TBT" && written == Bytes({1,2}) && client.m_sendQueue.empty());
    order.clear();
    written.clear();
    ready = entered = false;
}
static void limitedCapture(const void *data, size_t n) {
    if (AiGlobalStateMachine::getInstance().canSendAudio())
        AiWebSocketManager::getInstance().m_client.sendLimited(data, n);
}
static void service(bool unlocked) {
    for (;;) {
        std::unique_lock<std::mutex> lock(control);
        changed.wait(lock, [] { return ready || done; });
        const bool stop = done;
        ready = false;
        lock.unlock();
        flush(unlocked);
        if (stop) return;
    }
}
static void release(bool unlocked) {
    auto &c = AiWebSocketManager::getInstance().m_client;
    if (unlocked) {
        std::lock_guard<std::mutex> queueLock(c.m_sendQueueMutex);
        peak = c.m_sendQueue.size();
        CHECK(peak > 1);
    } else {
        CHECK(!c.m_sendQueueMutex.try_lock());
    }
    std::lock_guard<std::mutex> lock(control);
    CHECK(entered);
    released = true;
    changed.notify_all();
}
static void finish(std::thread &worker, Bytes &received) {
    {
        std::lock_guard<std::mutex> lock(control);
        done = true;
        changed.notify_all();
    }
    worker.join();
    CHECK(AiWebSocketManager::getInstance().m_client.m_sendQueue.empty());
    received = std::move(written);
}
} // namespace wsprobe

// Offline PCR02 callback replay. No network library, socket or device.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>
#include <cstdint>
#include "session_outbox.hpp"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
#define WS_LOGI(...) ((void)0)
#define WS_LOGD(...) ((void)0)
#define WS_LOGE(...) ((void)0)
#define WSDM_LOGI(...) ((void)0)
#define WSDM_LOGD(...) ((void)0)
#define WSDM_LOGE(...) ((void)0)
#define AI_WS_LOG(...) ((void)0)

namespace {
using namespace std::chrono_literals;
enum class GlobalState { WAITING, ACTIVE, PLAYING, STANDBY, SLEEP, DISABLED };
enum class WsEvent { CONNECTED, DISCONNECTED, ERROR, MESSAGE_TEXT, MESSAGE_BINARY };
enum lws_callback_reasons { LWS_CALLBACK_CLIENT_ESTABLISHED, LWS_CALLBACK_CLIENT_CLOSED,
    LWS_CALLBACK_CLIENT_CONNECTION_ERROR, LWS_CALLBACK_CLIENT_WRITEABLE, LWS_CALLBACK_CLIENT_RECEIVE };
enum lws_write_protocol { LWS_WRITE_TEXT, LWS_WRITE_BINARY };
constexpr size_t LWS_PRE = 16;
using Box = pcr02::SessionOutbox<LWS_PRE>;
constexpr auto kBinarySendStatsLogInterval = 30s;
struct lws { int id; };
struct AiGlobalStateMachine {
    std::atomic<GlobalState> m_currentState{GlobalState::ACTIVE};
    int starts{}, stops{};
    GlobalState getCurrentState() { return m_currentState.load(); }
    bool canSendAudio() const;
    void stopActiveTimer() { ++stops; }
    void startActiveTimer() { ++starts; }
    static AiGlobalStateMachine &getInstance() { static AiGlobalStateMachine sm; return sm; }
};
bool isSessionBeginPending() { return false; }
struct AiWebSocketClient {
    struct PendingSend {
        std::vector<unsigned char> data;
        bool is_binary;
        uint64_t epoch{};
    };
    std::queue<PendingSend> m_sendQueue;
    std::mutex m_sendQueueMutex;
    std::atomic<bool> m_connected{false};
    lws *m_wsi{};
    bool m_context{true}, m_manualDisconnect{}, m_autoReconnect{true}, m_running{true};
    int m_retryCount{}, m_sul{}, s_retry{}, sulReconnectCb{};
    std::string m_lastError;
    std::function<void(WsEvent,const void*,size_t,void*)> m_callback;
    void *m_userData{};
    void fireEvent(WsEvent, const void* = nullptr, size_t = 0);
    void scheduleReconnect();
    static int wsCallback(lws*, lws_callback_reasons, void*, void*, size_t);
    void flushPendingSends();
    int sendText(const std::string &);
    Box *box{};
    int sendGreeting(const std::string &text) {
        if (!box) return sendText(text);
        CHECK(text == "{\"type\":\"connected\"}");
        epoch = box->open();
        CHECK(epoch && box->push(epoch,false,text.data(),text.size()) == Box::Admission::accepted);
        return 0;
    }
    int sendBinary(const void*,size_t);

    // Private candidate. Only the service thread touches the transport.
    bool guarded{}, accepting{};
    uint64_t epoch{};
    unsigned stale{}, refused{};
    uint64_t cut(bool open) {
        std::lock_guard<std::mutex> lock(m_sendQueueMutex);
        accepting = open;
        if (box) {
            if (!open) box->close(epoch);
            return epoch;
        }
        return ++epoch;
    }
    int offer(uint64_t id, const void *data, size_t n);
    void drain();
};
struct AiWebSocketManager {
    AiWebSocketClient m_client;
    std::mutex m_callbackMutex;
    std::function<void(bool)> m_stateCallback;
    std::function<void(const std::string&)> m_msgCallback;
    std::function<void(const void*,size_t)> m_binCallback;
    void disableConnection() { CHECK(false); }
    void wsEventHandler(WsEvent,const void*,size_t);
    int sendBinary(const void*,size_t);
    static AiWebSocketManager &getInstance() { static AiWebSocketManager m; return m; }
};
thread_local uint64_t ticket;
auto &manager = AiWebSocketManager::getInstance();
auto &client = manager.m_client;
auto &sm = AiGlobalStateMachine::getInstance();
int retries{}, writable{};
bool fail{}, hold{}, entered{};
std::mutex gate;
std::condition_variable changed;
std::vector<std::string> output;
void *lws_context_user(void *p) { return p; }
void *lws_get_context(lws*) { return &client; }
bool lws_frame_is_binary(lws*) { return false; }
void lws_cancel_service(bool) {}
void lws_callback_on_writable(lws*) { ++writable; }
int lws_retry_sul_schedule(bool,int,int*,int*,int,int*) { ++retries; return 0; }
int lws_write(lws *socket, unsigned char *data, size_t n, lws_write_protocol type) {
    std::unique_lock<std::mutex> lock(gate);
    if (hold) {
        entered = true;
        changed.notify_all();
        CHECK(changed.wait_for(lock, 5s, [] { return !hold; }));
    }
    if (fail) return -1;
    std::string payload(reinterpret_cast<char*>(data), n);
    if (type == LWS_WRITE_TEXT && payload == "{\"type\":\"connected\"}") payload = "hello";
    output.push_back(std::to_string(socket->id) + (type == LWS_WRITE_TEXT ? "T" : "B") + payload);
    return static_cast<int>(n);
}
#include "reconnect_functions.inc"

int AiWebSocketClient::offer(uint64_t id, const void *data, size_t n) {
    if (box) {
        if (box->push(id,true,data,n) != Box::Admission::accepted) return -1;
        lws_cancel_service(m_context);
        return 0;
    }
    {
        std::lock_guard<std::mutex> lock(m_sendQueueMutex);
        if (!accepting || !m_connected || id != epoch || !data || !n) {
            ++refused;
            return -1;
        }
        auto p = static_cast<const unsigned char*>(data);
        m_sendQueue.push({{p,p+n},true,id});
    }
    lws_cancel_service(m_context);
    return 0;
}
void AiWebSocketClient::drain() {
    if (box) {
        while (m_connected && m_wsi) {
            auto result = box->writeOne([this](uint64_t id,bool audio,unsigned char *p,size_t n) {
                CHECK(id == epoch);
                return lws_write(m_wsi,p,n,audio ? LWS_WRITE_BINARY : LWS_WRITE_TEXT);
            });
            if (result == Box::Write::failed) m_connected = false;
            if (result != Box::Write::sent) break;
        }
        return;
    }
    std::unique_lock<std::mutex> lock(m_sendQueueMutex);
    while (m_connected && m_wsi && !m_sendQueue.empty()) {
        auto &item = m_sendQueue.front();
        if (item.is_binary && (!accepting || item.epoch != epoch)) {
            m_sendQueue.pop();
            ++stale;
            continue;
        }
        auto type = item.is_binary ? LWS_WRITE_BINARY : LWS_WRITE_TEXT;
        std::vector<unsigned char> buf(LWS_PRE);
        buf.insert(buf.end(),item.data.begin(),item.data.end());
        // Admission is final here. The sole consumer owns the front item.
        lock.unlock();
        int rc = lws_write(m_wsi,buf.data()+LWS_PRE,buf.size()-LWS_PRE,type);
        lock.lock();
        if (rc < 0) {
            m_connected = false;
            accepting = false;
            ++epoch;
            break;
        }
        m_sendQueue.pop();
    }
}

lws first{1}, second{2};
void event(lws &socket, lws_callback_reasons reason) {
    if (reason == LWS_CALLBACK_CLIENT_ESTABLISHED) client.m_wsi = &socket;
    CHECK(!client.wsCallback(&socket,reason,nullptr,nullptr,0));
}
void submit(uint64_t id, const std::string &data) {
    ticket = id;
    onAudioCaptured(data.data(),data.size());
    ticket = 0;
}
void setup(bool guarded) {
    CHECK(client.m_sendQueue.empty());
    client.guarded = guarded;
    client.stale = client.refused = 0;
    client.m_autoReconnect = true;
    retries = writable = sm.starts = sm.stops = 0;
    manager.m_stateCallback = onWebSocketState;
    client.m_callback = [](WsEvent e,const void* data,size_t n,void*) {
        if (client.guarded && (e == WsEvent::DISCONNECTED || e == WsEvent::ERROR))
            client.cut(false);
        manager.wsEventHandler(e,data,n);
        // Reopen only after the actual manager has queued its greeting.
        if (client.guarded && e == WsEvent::CONNECTED) client.cut(true);
    };
    event(first,LWS_CALLBACK_CLIENT_ESTABLISHED);
    event(first,LWS_CALLBACK_CLIENT_WRITEABLE);
    CHECK(output == std::vector<std::string>{"1Thello"});
    output.clear();
}
void reconnect(bool guarded, bool error, bool failedWrite) {
    setup(guarded);
    auto old = client.epoch;
    submit(old,"old");
    CHECK(!client.sendText("control"));
    if (failedWrite) {
        fail = true;
        event(first,LWS_CALLBACK_CLIENT_WRITEABLE);
        fail = false;
        CHECK(!client.m_connected && client.m_sendQueue.size() == 2);
    }
    event(first,error ? LWS_CALLBACK_CLIENT_CONNECTION_ERROR : LWS_CALLBACK_CLIENT_CLOSED);
    CHECK(!client.m_connected && !client.m_wsi && retries == 1);
    CHECK(sm.stops == (error ? 0 : 1));
    submit(old,"offline");
    CHECK(client.m_sendQueue.size() == 2);
    event(second,LWS_CALLBACK_CLIENT_ESTABLISHED);
    CHECK(sm.starts == 2 && writable >= 2);
    submit(old,"late");
    submit(client.epoch,"new");
    event(second,LWS_CALLBACK_CLIENT_WRITEABLE);
    if (guarded) {
        CHECK(output == std::vector<std::string>({"2Tcontrol","2Thello","2Bnew"}));
        CHECK(client.stale == 1 && client.refused == 2);
    } else {
        CHECK(output == std::vector<std::string>({"2Bold","2Tcontrol","2Thello","2Blate","2Bnew"}));
    }
    CHECK(client.m_sendQueue.empty());
    output.clear();
}
void duringWrite(bool guarded) {
    setup(guarded);
    auto old = client.epoch;
    submit(old,"admitted");
    submit(old,"pending");
    entered = false;
    hold = true;
    std::thread consumer([] { event(first,LWS_CALLBACK_CLIENT_WRITEABLE); });
    {
        std::unique_lock<std::mutex> lock(gate);
        CHECK(changed.wait_for(lock,5s,[] { return entered; }));
    }
    sm.m_currentState = GlobalState::WAITING;
    if (guarded) client.cut(false);
    submit(old,"inactive");
    sm.m_currentState = GlobalState::ACTIVE;
    if (guarded) {
        auto now = client.cut(true);
        submit(old,"late");
        submit(now,"new");
    }
    {
        std::lock_guard<std::mutex> lock(gate);
        hold = false;
        changed.notify_all();
    }
    consumer.join();
    if (guarded) {
        CHECK(output == std::vector<std::string>({"1Badmitted","1Bnew"}));
        CHECK(client.stale == 1 && client.refused == 1);
    } else {
        // The original consumer holds the queue mutex through both writes.
        // Submit after it releases the mutex, without blocking the test gate.
        submit(old,"late");
        submit(client.epoch,"new");
        event(first,LWS_CALLBACK_CLIENT_WRITEABLE);
        CHECK(output == std::vector<std::string>({"1Badmitted","1Bpending","1Blate","1Bnew"}));
    }
    output.clear();
}
void rollover() {
    setup(true);
    // Equal audio content must not be used to decide session ownership.
    for (unsigned i = 0; i < 256; ++i) {
        auto old = client.epoch;
        submit(old,"same");
        client.cut(false);
        submit(old,"same");
        auto now = client.cut(true);
        submit(old,"same");
        submit(now,"same");
        event(first,LWS_CALLBACK_CLIENT_WRITEABLE);
        CHECK(output == std::vector<std::string>{"1Bsame"});
        CHECK(client.m_sendQueue.empty() && client.stale == i+1 && client.refused == 2*(i+1));
        output.clear();
    }
}
}
#ifdef PCR02_RECONNECT_STREAM
// One test process per stream. Capture is the single event driver here.
static std::vector<std::string> frames;
static uint64_t original;
static Box fixedBox;
void fixedStart() {
    client.box = &fixedBox;
}
void reconnectStart(bool guarded) {
    setup(guarded);
    original = client.epoch;
}
// Service events are serialized by the lockstep publisher. Capture binds
// the ticket once when installed and never borrows a later connection's id.
uint64_t handoffTicket() {
    std::lock_guard<std::mutex> lock(client.m_sendQueueMutex);
    CHECK(client.m_connected && (!client.guarded || client.accepting));
    return client.epoch;
}
void handoffSubmit(uint64_t id, const void *data, size_t n) {
    ticket = id;
    onAudioCaptured(data,n);
    ticket = 0;
}
void handoffDisconnect(size_t cycle) {
    auto &socket = cycle % 2 ? second : first;
    CHECK(client.m_wsi == &socket);
    if (client.box) CHECK(client.box->stats().depth == 24 && client.m_sendQueue.empty());
    else CHECK(client.m_sendQueue.size() == 24);
    fail = true;
    event(socket,LWS_CALLBACK_CLIENT_WRITEABLE);
    fail = false;
    event(socket,cycle % 2 ? LWS_CALLBACK_CLIENT_CONNECTION_ERROR : LWS_CALLBACK_CLIENT_CLOSED);
    CHECK(!client.m_connected && !client.m_wsi && retries == int(cycle+1));
}
void handoffReconnect(size_t cycle) {
    event(cycle % 2 ? first : second,LWS_CALLBACK_CLIENT_ESTABLISHED);
    CHECK(client.m_connected);
    if (client.box) CHECK(client.box->stats().depth == 1 && client.m_sendQueue.empty());
    else CHECK(client.m_sendQueue.size() == 25);
}
void handoffFlush(size_t cycle) {
    event(cycle % 2 ? first : second,LWS_CALLBACK_CLIENT_WRITEABLE);
}
void handoffCheck(size_t cycle, const unsigned char *source, size_t count, bool timed, bool stalled) {
    CHECK(count > 36 && client.m_sendQueue.empty());
    if (client.box) {
        auto stats = client.box->stats();
        CHECK(!stats.depth && !stats.writing && !stats.invalid);
        CHECK(stats.failed == cycle+1 && stats.purged == 23*(cycle+1));
        CHECK(stats.rejected == 4*(cycle+1));
        CHECK(stats.full == (stalled ? (count-36-Box::audioLimit)*(cycle+1) : 0));
        CHECK(stats.peak == (stalled ? Box::audioLimit : 24));
        CHECK(stats.accepted == stats.sent + stats.purged + stats.failed);
    } else {
        CHECK(client.stale == (client.guarded ? 24*(cycle+1) : 0));
        CHECK(client.refused == (client.guarded ? 4*(cycle+1) : 0));
    }
    const std::string socket = cycle % 2 ? "1" : "2";
    size_t pos = 0;
    for (size_t i=0; i<count; ++i) {
        if (i == 24) CHECK(output.at(pos++) == socket+"Thello");
        if (stalled && i >= 36+Box::audioLimit) continue;
        if ((i >= 28 && i < 32) || (client.guarded && i < 28) ||
            (timed && i >= 32 && i < 36)) continue;
        CHECK(output.at(pos++) == socket+"B"+std::string(
            reinterpret_cast<const char *>(source+i*1280),1280));
    }
    CHECK(output.size() == pos);
    output.clear();
}
void fixedReport() {
    auto s = fixedBox.stats();
    std::fprintf(stderr,"box_bytes=%zu peak=%zu refused_full=%zu purged=%zu failed=%zu stale=%zu sent=%zu\n",
                 sizeof(fixedBox),s.peak,s.full,s.purged,s.failed,s.rejected,s.sent);
}
void reconnectFrame(const void *data, size_t n) {
    CHECK(n == 1280);
    frames.emplace_back(static_cast<const char*>(data), n);
    const auto index = frames.size()-1;
    if (index == 28) {
        fail = true;
        event(first,LWS_CALLBACK_CLIENT_WRITEABLE);
        fail = false;
        event(first,LWS_CALLBACK_CLIENT_CLOSED);
        CHECK(retries == 1 && !client.m_connected && client.m_sendQueue.size() == 28);
    }
    if (index == 32) event(second,LWS_CALLBACK_CLIENT_ESTABLISHED);
    // Four delayed tasks carry the original capture token across restart.
    submit(index < 36 ? original : client.epoch, frames.back());
    if (index >= 32) event(second,LWS_CALLBACK_CLIENT_WRITEABLE);
}
void reconnectFinish(const std::vector<unsigned char> &source) {
    CHECK(frames.size() > 36 && source.size() == frames.size()*1280);
    size_t out = 0;
    for (size_t i = 0; i < frames.size(); ++i) {
        CHECK(!std::memcmp(source.data() + i*1280,frames[i].data(),1280));
        if (i == 28) CHECK(output.at(out++) == "2Thello");
        if ((i >= 28 && i < 32) || (client.guarded && i < 36)) continue;
        CHECK(output.at(out++) == "2B"+frames[i]);
    }
    CHECK(output.size() == out && client.m_sendQueue.empty());
    CHECK(client.stale == (client.guarded ? 28u : 0u));
    CHECK(client.refused == (client.guarded ? 8u : 0u));
    std::fprintf(stderr, "previous=%d offline=4 fresh=%zu sent=%zu\n",
                 client.guarded ? 0 : 32,frames.size()-36,out-1);
}
#else
int main() {
    for (bool guarded : {false,true}) {
        for (bool error : {false,true})
            for (bool failedWrite : {false,true}) reconnect(guarded,error,failedWrite);
        duringWrite(guarded);
    }
    rollover();
    client.m_autoReconnect = false;
    retries = 0;
    event(first,LWS_CALLBACK_CLIENT_CLOSED);
    CHECK(!retries);
    std::puts("reconnect=8 in_flight=2 rollover=256 reconnect_disabled=1");
}
#endif

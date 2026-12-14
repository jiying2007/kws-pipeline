// Isolated native subscriber and delayed downstream consumer. Synthetic clock only.
static bool pipeline;
namespace {
using Token = pcr02::CallbackSession::Token;
struct DeferredFrame {
    Token token;
    std::string event;
    std::vector<unsigned char> pcm;
};
std::vector<DeferredFrame> tasks;
std::vector<std::string> originals;
Token detectionToken;
std::mutex admission;
std::condition_variable arrival;
bool holdView, viewReady;
uint64_t floorSeq, cutMs = 999, nowMs = 1040;
unsigned oldCommit, oldCapture, invalidStamp;
}

void input_wait(const common::FrameView &) {
    if (!pipeline) return;
    std::unique_lock<std::mutex> lock(admission);
    if (!holdView) return;
    viewReady = true;
    arrival.notify_all();
    CHECK(arrival.wait_for(lock, 10s, [] { return !holdView; }));
}

static Token admit_input(const common::FrameView &view) {
    std::lock_guard<std::mutex> lock(admission);
    pcr02::PcmStamp stamp{};
    if (!pcr02::read_pcm_stamp(view, stamp) || !stamp.capture_ms || stamp.capture_ms > nowMs) {
        ++invalidStamp;
        return 0;
    }
    if (stamp.sequence <= floorSeq) {
        ++oldCommit;
        return 0;
    }
    if (stamp.capture_ms <= cutMs) {
        ++oldCapture;
        return 0;
    }
    return sink.snapshot();
}

#include "native_bounded.inc"

static void copy_detection(const char *json) {
    CHECK(json && *json && currentInput && !detectionToken);
    detectionToken = currentInput;
    originals.emplace_back(json);
}

// Native worker calls forward after detection and completion on the same frame.
// Own the bytes and the token, never a borrowed view or the worker's TLS address.
static void copy_task(const unsigned char *data, unsigned n) {
    CHECK(currentInput && hits == posts);
    const auto index = bounded ? bounded->produced : tasks.size();
    const bool event = !hit_blocks.empty() && hit_blocks.back() == index;
    CHECK(detectionToken == (event ? currentInput : 0));
    if (bounded) bounded->push(data, n, event ? std::string_view(originals.back()) : std::string_view{});
    else tasks.push_back({currentInput, event ? originals.back() : std::string{}, {data, data+n}});
    detectionToken = 0;
}

static void pipeline_test(common::ShmPublisher &pub, const char *position, const char *second,
                          const char *depth, const char *backlog) {
    char *end = nullptr;
    const auto trigger = std::strtoul(position, &end, 10);
    CHECK(position != end && !*end && trigger < 10000);
    auto pool = common::FramePoolRegistry::instance().attach(common::ChannelList::channel_audio_pcm_);
    CHECK(pool);
    const Token previous = sink.open();
    CHECK(previous);
    std::thread worker;
    if (second) {
        if (!std::strcmp(depth, "8")) bounded = std::make_unique<QueueTrial<8>>();
        else if (!std::strcmp(depth, "12")) bounded = std::make_unique<QueueTrial<12>>();
        else if (!std::strcmp(depth, "16")) bounded = std::make_unique<QueueTrial<16>>();
        else CHECK(false);
        bounded->backlog = std::strtoul(backlog, &end, 10);
        CHECK(backlog != end && !*end && bounded->backlog && bounded->backlog <= 32);
        bounded->trigger = trigger;
        bounded->second = std::strtoul(second, &end, 10);
        CHECK(second != end && !*end && bounded->second > trigger+bounded->backlog+2 && bounded->second < 10000);
        worker = std::thread([] { bounded->consume(); });
    }
    unsigned char block[1280];
    std::vector<unsigned char> expected;
    size_t index = 0, split = 0;
    uint64_t seq = 0;
    while (size_t n = std::fread(block, 1, sizeof block, stdin)) {
        CHECK(n % 2 == 0);
        expected.insert(expected.end(), block, block+n);
        const uint64_t capture = 1000 + index*40;
        {
            std::lock_guard<std::mutex> lock(admission);
            nowMs = capture + 40;
        }
        publish(pub, block, n, audio_meta(++seq, capture));
        wait_bytes(expected.size());
        if (bounded) bounded->step(index);
        if (index++ != trigger) continue;
        CHECK(hits == 1 && posts == 1 && (bounded || tasks.back().event == originals.at(0)));
        split = expected.size();
        unsigned char stale[1280]{};
        {
            std::lock_guard<std::mutex> lock(admission);
            holdView = true;
        }
        common::FrameSlot *slot = nullptr;
        auto dst = pub.acquire(sizeof stale, &slot);
        CHECK(dst && slot);
        std::memcpy(dst, stale, sizeof stale);
        // A skewed but plausible timestamp on a pre-cut commit must not bypass seq.
        pub.commit(slot, audio_meta(++seq, capture+21));
        {
            std::unique_lock<std::mutex> lock(admission);
            CHECK(arrival.wait_for(lock, 10s, [] { return viewReady; }));
        }
        CHECK(!set_wakeup_enabled(0));
        CHECK(sink.try_close(previous));
        {
            std::lock_guard<std::mutex> lock(admission);
            floorSeq = pool->attachSubscriber();
            pool->unsubscribe(floorSeq);
            CHECK(floorSeq == seq);
            cutMs = capture + 20;
            CHECK(sink.open() > previous);
        }
        CHECK(!set_wakeup_enabled(1));
        if (bounded) bounded->reopen();
        {
            std::lock_guard<std::mutex> lock(admission);
            holdView = false;
            arrival.notify_all();
        }
        // Delay commit, equal tick, impossible future, missing metadata.
        for (auto ms : {capture, capture+20, capture+41})
            publish(pub, stale, sizeof stale, audio_meta(++seq, ms));
        publish(pub, stale, sizeof stale);
        ++seq;
    }
    CHECK(!std::ferror(stdin) && split && expected.size() > split);
    CHECK(!pause_wakeup_audio());
    CHECK(hits == 2 && posts == 2 && expected == forwarded);
    CHECK((bounded ? bounded->produced : tasks.size()) == index);
    CHECK(originals.size() == 2 && originals.front() != originals.back() && !detectionToken);
    CHECK(oldCommit == 1 && oldCapture == 2 && invalidStamp == 2);
    if (bounded) {
        bounded->close();
        worker.join();
        bounded->finish(expected, originals.back());
        CHECK(sink.try_close(sink.snapshot()));
        return;
    }
    // Worst-case delayed execution after both words have arrived. Compare
    // refreshing identity on this thread against carrying the original token.
    std::thread consumer([&] {
        CHECK(!currentInput);
        std::vector<unsigned char> accepted, refreshed;
        std::vector<std::string> events, control;
        for (const auto &item : tasks) {
            CHECK(sink.deliver(sink.snapshot(), [&] {
                refreshed.insert(refreshed.end(), item.pcm.begin(), item.pcm.end());
                if (!item.event.empty()) control.push_back(item.event);
            }));
            const bool ok = sink.deliver(item.token, [&] {
                accepted.insert(accepted.end(), item.pcm.begin(), item.pcm.end());
                if (!item.event.empty()) events.push_back(item.event);
            });
            CHECK(ok == (item.token != previous));
        }
        CHECK(control == originals && refreshed == expected);
        CHECK(events.size() == 1 && events.front() == originals.back());
        std::fprintf(stderr, "retained_json=%s\n", events.front().c_str());
        CHECK(accepted == std::vector<unsigned char>(expected.begin()+split, expected.end()));
    });
    consumer.join();
    CHECK(sink.try_close(sink.snapshot()));
    std::fprintf(stderr, "pipeline commit=%u capture=%u invalid=%u old_bytes=%zu new_bytes=%zu control=2 kept=1\n",
                 oldCommit, oldCapture, invalidStamp, split, expected.size()-split);
}

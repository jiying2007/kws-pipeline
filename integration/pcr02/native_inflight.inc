// Isolated test. Stall the first detection before its paired post and PCM forward.
// The controller and worker synchronize via guard, never a timing assumption.
enum class SwitchPhase { initial, closing, reopened };
#include "callback_session.hpp"
static pcr02::CallbackSession sink;
static bool fenced;
// Only the serial audio worker accesses this token. The controller cannot replace it.
static pcr02::CallbackSession::Token pairedToken;
static unsigned sinkPosts, rejectedPosts, rejectedPcm;
static std::vector<unsigned char> consumed;
static bool fromInput, beforeDetection, ordinary;
static unsigned acceptedHits, rejectedHits;
static size_t targetBlock;
static bool probing, stalled, releaseHit;

static void block_worker() {
    std::unique_lock<std::mutex> lock(guard);
    stalled = true;
    notified.notify_all();
    CHECK(notified.wait_for(lock, 10s, [] { return releaseHit; }));
}

#ifdef PCR02_INPUT_TOKEN
thread_local std::uint64_t currentInput;
#include "native_pipeline.inc"
std::uint64_t input_session(const common::FrameView &view) {
    if (pipeline) return admit_input(view);
    return fromInput ? sink.snapshot() : 1;
}
void input_barrier(bool detection) {
    if (!fromInput || forwarded.size()/1280 != targetBlock) return;
    if ((beforeDetection && detection) || (ordinary && !detection)) block_worker();
}
#endif
static SwitchPhase phase = SwitchPhase::initial;
static unsigned latePost, latePcm, drainedPost, drainedPcm;

#ifdef PCR02_POST_PROBE
namespace completion_probe {
enum class GlobalState { WAITING, STANDBY, PLAYING, PROTECT, ACTIVE, DISABLED };
struct AiGlobalStateMachine {
    GlobalState state = GlobalState::DISABLED;
    unsigned detected = 0, finished = 0;
    static AiGlobalStateMachine &getInstance() {
        static AiGlobalStateMachine spy;
        return spy;
    }
    GlobalState getCurrentState() const { return state; }
    void onWakeupDetected() { ++detected; }
    void onWakeupSoundFinished() { ++finished; }
};
static bool pending;
static bool isSessionBeginPending() { return pending; }
#define AI_WS_LOG(...) ((void)0)
#include "completion_probe.inc"
#undef AI_WS_LOG
static void check_dispatch(bool reopened) {
    auto &spy = AiGlobalStateMachine::getInstance();
    spy.state = reopened ? GlobalState::WAITING : GlobalState::DISABLED;
    pending = true;
    onWakeupSoundDone();
    CHECK(!spy.detected && !spy.finished);
    pending = false;
    onWakeupSoundDone();
    CHECK(spy.detected == unsigned(reopened) && !spy.finished);
    std::fprintf(stderr, "post_probe detected=%u\n", spy.detected);
}
} // namespace completion_probe
#endif

static void stall_first_hit() {
    if (fromInput) {
#ifdef PCR02_INPUT_TOKEN
        const bool delivered = sink.deliver(currentInput, [] { ++acceptedHits; });
        CHECK(delivered == !(beforeDetection && hits == 1));
        if (!delivered) ++rejectedHits;
        if (!beforeDetection && !ordinary && hits == 1) block_worker();
#endif
        return;
    }
    if (fenced) {
        CHECK(!pairedToken);
        pairedToken = sink.snapshot();
        CHECK(pairedToken);
    }
    if (!probing || hits != 1) return;
    block_worker();
}

static void dispatch_post() {
    if (fenced) ++sinkPosts;
    if (fromInput) return;
    if (!probing || posts != 1) return;
    std::lock_guard<std::mutex> lock(guard);
    latePost += phase == SwitchPhase::reopened;
    drainedPost += phase == SwitchPhase::closing;
#ifdef PCR02_POST_PROBE
    completion_probe::check_dispatch(phase == SwitchPhase::reopened);
#endif
}

static void record_post() {
#ifdef PCR02_INPUT_TOKEN
    if (fromInput) {
        const bool delivered = sink.deliver(currentInput, dispatch_post);
        CHECK(delivered == (ordinary || posts == 2));
        if (!delivered) ++rejectedPosts;
        return;
    }
#endif
    if (!fenced) return dispatch_post();
    if (!sink.deliver(pairedToken, dispatch_post)) {
        CHECK(posts == 1);
        ++rejectedPosts;
    }
}

static void record_pcm(const unsigned char *p, unsigned n) { // called with guard held
#ifdef PCR02_INPUT_TOKEN
    if (pipeline) {
        copy_task(p, n);
        return;
    }
    if (fromInput) {
        const bool delivered = sink.deliver(currentInput, [=] { consumed.insert(consumed.end(), p, p+n); });
        CHECK(delivered == (forwarded.size()/1280 != targetBlock));
        if (!delivered) ++rejectedPcm;
        return;
    }
#endif
    if (fenced) {
        if (pairedToken) {
            if (!sink.deliver(pairedToken, [=] { consumed.insert(consumed.end(), p, p+n); })) {
                CHECK(posts == 1 && rejectedPosts == 1);
                ++rejectedPcm;
            }
            pairedToken = 0;
        } else {
            consumed.insert(consumed.end(), p, p+n);
        }
        return;
    }
    if (!probing || !stalled || latePcm || drainedPcm) return;
    CHECK(posts == 1);
    latePcm += phase == SwitchPhase::reopened;
    drainedPcm += phase == SwitchPhase::closing;
}

static void inflight_test(common::ShmPublisher &pub, bool drain, const char *position) {
    char *end = nullptr;
    const auto trigger = std::strtoul(position, &end, 10);
    CHECK(position != end && !*end && trigger < 10000);
    targetBlock = trigger;
    unsigned char block[1280];
    std::vector<unsigned char> expected;
    size_t index = 0;
    while (size_t n = std::fread(block, 1, sizeof block, stdin)) {
        CHECK(n % 2 == 0);
        expected.insert(expected.end(), block, block+n);
        publish(pub, block, n);
        if (index++ == trigger) {
            {
                std::unique_lock<std::mutex> lock(guard);
                CHECK(notified.wait_for(lock, 10s, [] { return stalled; }));
                CHECK(hits == unsigned(!beforeDetection) && posts == unsigned(ordinary));
                CHECK(forwarded.size() == trigger*1280);
            }
            // Fill the pending queue with four distinguishable old-session frames.
            unsigned char pending[1280]{};
            for (unsigned i = 1; i <= 4; ++i) {
                pending[0] = i;
                publish(pub, pending, sizeof pending);
            }
            CHECK(!set_wakeup_enabled(0));
            if (fenced) {
                auto previous = sink.snapshot();
                CHECK(sink.try_close(previous));
                CHECK(sink.open() > previous);
            }
            if (!drain) CHECK(!set_wakeup_enabled(1));
            {
                std::lock_guard<std::mutex> lock(guard);
                phase = drain ? SwitchPhase::closing : SwitchPhase::reopened;
                releaseHit = true;
                notified.notify_all();
            }
            if (drain) {
                // Only the external controller can wait for the worker to quiesce.
                CHECK(!pause_wakeup_audio());
                {
                    std::lock_guard<std::mutex> lock(guard);
                    CHECK(drainedPost == 1 && drainedPcm == 1 && forwarded == expected);
                    phase = SwitchPhase::reopened;
                }
                CHECK(!set_wakeup_enabled(1) && !resume_wakeup_audio());
            }
        }
        wait_bytes(expected.size());
        CHECK(!std::memcmp(forwarded.data()+expected.size()-n, block, n));
    }
    CHECK(!std::ferror(stdin) && index > trigger+1);
    CHECK(!pause_wakeup_audio());
    CHECK(forwarded == expected && hits == 2 && posts == 2);
    if (fenced) {
        CHECK(!pairedToken && rejectedPosts == unsigned(!ordinary) && rejectedPcm == 1);
        CHECK(sinkPosts == 1 + unsigned(ordinary));
        CHECK(expected.size() >= (trigger+1)*1280);
        expected.erase(expected.begin()+trigger*1280, expected.begin()+(trigger+1)*1280);
        CHECK(consumed == expected && sink.try_close(sink.snapshot()));
        if (fromInput) {
            CHECK(rejectedHits == unsigned(beforeDetection) && acceptedHits == 2-rejectedHits);
            std::fprintf(stderr, "input hits=%u posts=%u rejected_pcm=%u bytes=%zu\n",
                         acceptedHits, sinkPosts, rejectedPcm, consumed.size());
        } else {
            std::fprintf(stderr, "fence rejected_post=%u rejected_pcm=%u accepted_post=%u bytes=%zu\n",
                         rejectedPosts, rejectedPcm, sinkPosts, consumed.size());
        }
    }
    CHECK(latePost == unsigned(!drain && !fenced) && latePcm == unsigned(!drain && !fenced));
    std::fprintf(stderr, "inflight late_post=%u late_pcm=%u closing_post=%u closing_pcm=%u\n",
                 latePost, latePcm, drainedPost, drainedPcm);
}

// Isolated host or ARM user-mode adapter exercise. No device or vendor engine.
#include "wakeup_test.h"
#include "hdi_ai.h"
#include "log/ai_log.h"
#include "log/logger.h"
#include "shm_channel_config.h"
#include "channel_list.h"
#include "shm_pub_sub.h"
#include "sensor_info.pb.h"
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
using namespace std::chrono_literals;

namespace common {
bool ShouldLog(spdlog::level::level_enum) { return false; }
std::shared_ptr<spdlog::logger> GetLogger(const std::string &) { return {}; }
}
int ai_log_enabled(int level) { return level >= AI_LOG_LEVEL_ERROR; }
void ai_log_write(int, const char *, const char *, const char *, int, const char *, ...) { std::abort(); }

static VSHDIAI_AiEventCallback_t registered;
static bool reject;
VS_S32 VSHDIAI_RegisterEventCallback(VSHDIAI_AiEventCallback_t cb) {
    CHECK(cb && !registered);
    if (reject) return -1;
    registered = cb;
    return 0;
}
VS_S32 VSHDIAI_UnRegisterEventCallback(VSHDIAI_AiEventCallback_t cb) {
    CHECK(registered && registered == cb);
    registered = nullptr;
    return 0;
}

static std::mutex guard;
static std::condition_variable notified;
static bool hold, entered;
static std::vector<unsigned char> forwarded;
static std::vector<int> vad;
static unsigned hits, posts;
static std::vector<size_t> hit_blocks;

static void record_pcm(const unsigned char *, unsigned);

static void forward(const void *data, unsigned size) {
    std::unique_lock<std::mutex> lock(guard);
    if (hold) {
        CHECK(stop_wakeup_test() == -1 && start_wakeup_test() == -1);
        entered = true;
        notified.notify_all();
        CHECK(notified.wait_for(lock, 5s, [] { return !hold; }));
    }
    auto p = static_cast<const unsigned char *>(data);
    record_pcm(p, size);
    forwarded.insert(forwarded.end(), p, p + size);
    notified.notify_all();
}

static void publish(common::ShmPublisher &pub, const unsigned char *data, size_t n,
                    const google::protobuf::MessageLite &meta = proto::sensor_info::AudioFrameMeta{}) {
    common::FrameSlot *slot = nullptr;
    auto dst = pub.acquire(n, &slot);
    CHECK(dst && slot);
    std::memcpy(dst, data, n);
    pub.commit(slot, meta);
    // No other producer. Wait for the actual subscriber to release the view.
    auto until = std::chrono::steady_clock::now() + 5s;
    while (slot->refcount.load() || slot->readers.load()) {
        CHECK(std::chrono::steady_clock::now() < until);
        std::this_thread::sleep_for(100us);
    }
}

static void wait_bytes(size_t n) {
    std::unique_lock<std::mutex> lock(guard);
    CHECK(notified.wait_for(lock, 5s, [=] { return forwarded.size() >= n; }));
    CHECK(forwarded.size() == n);
}

static void exercise(common::ShmPublisher &pub) {
    VSHDIAI_AiEventData_t event{};
    event.u8WakeState = 1;
    registered(AI_EVENT_TYPE_VAD, &event, nullptr);
    event.u32StructSize = sizeof(event);
    event.u8Warmup = 1;
    registered(AI_EVENT_TYPE_VAD, &event, nullptr);
    event.u8Warmup = 0;
    registered(AI_EVENT_TYPE_VAD, &event, nullptr);
    CHECK(vad == std::vector<int>({0, 1}));
    CHECK(!set_wakeup_scene(WAKEUP_SCENE_NIGHT));
    CHECK(!set_wakeup_scene(WAKEUP_SCENE_PLAYING));
    CHECK(!set_wakeup_scene(WAKEUP_SCENE_NORMAL));
    unsigned char block[1280]{};
    CHECK(!pause_wakeup_audio());
    publish(pub, block, sizeof block);
    CHECK(!resume_wakeup_audio());
    publish(pub, block, 1);
    CHECK(!set_wakeup_enabled(0));
    {
        std::lock_guard<std::mutex> lock(guard);
        hold = true;
    }
    block[0] = 1;
    publish(pub, block, sizeof block);
    {
        std::unique_lock<std::mutex> lock(guard);
        CHECK(notified.wait_for(lock, 5s, [] { return entered; }));
    }
    for (unsigned i = 2; i <= 18; ++i) {
        block[0] = static_cast<unsigned char>(i);
        publish(pub, block, sizeof block);
    }
    {
        std::lock_guard<std::mutex> lock(guard);
        hold = false;
        notified.notify_all();
    }
    wait_bytes(2560);
    CHECK(!pause_wakeup_audio());
    CHECK(forwarded[0] == 1 && forwarded[1280] == 18);
    CHECK(!set_wakeup_enabled(1) && !resume_wakeup_audio());
    CHECK(!stop_wakeup_test() && !stop_wakeup_test() && !registered && !pub.subscriberCount());
    CHECK(!start_wakeup_test() && pub.subscriberCount() == 1);
    publish(pub, block, sizeof block);
    wait_bytes(3840);
}

#include "native_capture.inc"
#ifdef PCR02_CAPTURE_DISPATCH
#include "native_dispatch.inc"
#endif
#include "native_boundary.inc"
#if defined(PCR02_CAPTURE_CUT) && defined(PCR02_SEND_PROBE)
#include "native_handoff.inc"
#endif
#include "native_inflight.inc"

int main(int argc, char **argv) {
    probing = argc == 4 && !std::strcmp(argv[1], "--inflight");
    fenced = probing && !std::strcmp(argv[2], "fence");
#ifdef PCR02_INPUT_TOKEN
    pipeline = (argc == 3 && !std::strcmp(argv[1], "--pipeline")) ||
               ((argc == 4 || argc == 6) && !std::strcmp(argv[1], "--bounded"));
    beforeDetection = probing && !std::strcmp(argv[2], "pre");
    ordinary = probing && !std::strcmp(argv[2], "pcm");
    fromInput = beforeDetection || ordinary || (probing && !std::strcmp(argv[2], "hit"));
    fenced = fenced || fromInput;
#endif
    if (fenced) CHECK(sink.open());
    constexpr auto cfg = common::kShmAudioPcmConfig;
    common::ShmPublisher pub(common::ChannelList::channel_audio_pcm_, cfg.max_payload, cfg.queue_size);
    CHECK(!wakeup_module_init() && !pub.subscriberCount());
    CHECK(!set_wakeup_callback([](const char *s) {
        CHECK(hits == posts);
        hit_blocks.push_back(forwarded.size() / 1280);
        ++hits;
#ifdef PCR02_INPUT_TOKEN
        if (pipeline) copy_detection(s);
#endif
        std::puts(s);
        stall_first_hit();
    }));
    CHECK(!set_wakeup_post_sound_callback([] { CHECK(hits == posts + 1); ++posts; record_post(); }));
    CHECK(!set_audio_forward_callback(forward));
    CHECK(!set_vad_callback([](int state) { vad.push_back(state); }));
    reject = true;
    CHECK(start_wakeup_test() != 0 && !registered && !pub.subscriberCount());
    reject = false;
    CHECK(!start_wakeup_test() && !start_wakeup_test() && registered && pub.subscriberCount() == 1);
    const bool timed = argc == 2 && !std::strcmp(argv[1], "--timed");
    const bool boundary_test_mode = timed || (argc == 2 && !std::strcmp(argv[1], "--boundary"));
#ifdef PCR02_INPUT_TOKEN
    if (pipeline) {
        pipeline_test(pub, argv[2], argc >= 4 ? argv[3] : nullptr,
                      argc == 6 ? argv[4] : "8", argc == 6 ? argv[5] : "12");
    } else
#endif
    if (probing) {
        CHECK(fenced || !std::strcmp(argv[2], "raw") || !std::strcmp(argv[2], "drain"));
        inflight_test(pub, !std::strcmp(argv[2], "drain"), argv[3]);
    } else if (boundary_test_mode) {
        boundary_test(pub, timed);
    } else if (argc == 3 && !std::strcmp(argv[1], "--capture")) {
#ifdef PCR02_CAPTURE_DISPATCH
        if (!std::strncmp(argv[2], "dispatch-", 9)) dispatch_test(pub, argv[2]);
        else
#endif
#if defined(PCR02_CAPTURE_CUT) && defined(PCR02_SEND_PROBE)
        if (!std::strcmp(argv[2],"handoff") || !std::strcmp(argv[2],"integrated") ||
            !std::strcmp(argv[2],"fixed") || !std::strcmp(argv[2],"stalled") ||
            !std::strcmp(argv[2],"epoch-only") || !std::strcmp(argv[2],"stamp-only"))
            handoff_test(pub, std::string(argv[2]));
        else
#endif
#ifdef PCR02_SEND_PROBE
        if (!std::strcmp(argv[2], "reconnect") || !std::strcmp(argv[2], "guarded"))
            reconnect_test(pub, !std::strcmp(argv[2], "guarded"));
        else
#endif
        capture_test(pub, argv[2]);
    } else if (argc == 2 && !std::strcmp(argv[1], "--self-test")) {
        exercise(pub);
        time_contract();
        CHECK(hits == 0);
    } else {
        const bool disabled = argc == 2 && !std::strcmp(argv[1], "--disabled");
        const bool paced = argc == 2 && !std::strcmp(argv[1], "--paced");
        const bool toggle = argc == 3 && !std::strcmp(argv[1], "--toggle");
        const bool restart = argc == 3 && !std::strcmp(argv[1], "--restart");
        const bool scene = argc == 3 && !std::strcmp(argv[1], "--scene");
        const bool split = toggle || restart || scene || (argc == 3 && !std::strcmp(argv[1], "--pause"));
        CHECK(argc == 1 || disabled || split || paced);
        size_t boundary = 0;
        if (split) {
            char *end = nullptr;
            boundary = std::strtoul(argv[2], &end, 10);
            CHECK(*end == 0 && boundary && boundary % 1280 == 0);
        }
        if (disabled) CHECK(!set_wakeup_enabled(0));
        unsigned char block[1280];
        size_t total = 0;
        std::vector<unsigned char> expected;
        auto origin = std::chrono::steady_clock::now();
        while (size_t n = std::fread(block, 1, sizeof block, stdin)) {
            CHECK(n % 2 == 0);
            if (paced) {
                if (!total) origin = std::chrono::steady_clock::now();
                std::this_thread::sleep_until(origin + 40ms * (total / 1280));
                common::FrameSlot *slot = nullptr;
                auto dst = pub.acquire(n, &slot);
                CHECK(dst && slot);
                std::memcpy(dst, block, n);
                pub.commit(slot, proto::sensor_info::AudioFrameMeta{});
                expected.insert(expected.end(), block, block + n);
                total += n;
                continue;
            }
            if (split && total == boundary) {
                if (toggle) {
                    CHECK(!set_wakeup_enabled(0) && !set_wakeup_enabled(1));
                } else if (restart) {
                    CHECK(!stop_wakeup_test() && !registered && !pub.subscriberCount());
                    CHECK(!start_wakeup_test() && registered && pub.subscriberCount() == 1);
                } else if (scene) {
                    CHECK(!set_wakeup_scene(WAKEUP_SCENE_PLAYING));
                } else {
                    CHECK(!pause_wakeup_audio());
                    publish(pub, block, n);
                    CHECK(!resume_wakeup_audio());
                }
            }
            publish(pub, block, n);
            wait_bytes(total + n);
            CHECK(!std::memcmp(forwarded.data() + total, block, n));
            total += n;
        }
        CHECK(total && total > boundary && !std::ferror(stdin));
        if (paced) {
            wait_bytes(total);
            CHECK(forwarded == expected);
        }
    }
    if (!boundary_test_mode && (argc != 3 || std::strcmp(argv[1], "--capture"))) {
        CHECK(!wakeup_module_deinit() && !registered && !pub.subscriberCount());
        CHECK(!pub.forcedReclaimCount());
    }
    CHECK(hits == posts);
    for (size_t block : hit_blocks) std::fprintf(stderr, "hit_block=%zu\n", block);
    std::fprintf(stderr, "forwarded=%zu hits=%u posts=%u\n", forwarded.size(), hits, posts);
}

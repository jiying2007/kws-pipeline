#include "capture_boundary.hpp"
#include "capture_time.hpp"
#ifdef PCR02_CAPTURE_CUT
#include <atomic>
std::atomic<std::uint64_t> testCaptureNowMs{0};
#endif

static proto::sensor_info::AudioFrameMeta audio_meta(uint64_t seq, uint64_t capture_ms) {
    proto::sensor_info::AudioFrameMeta meta;
    meta.set_pts_us(1797000000000000ULL + seq * 40000);
    meta.set_seq(seq - 1);
    meta.set_timestamp_ms(capture_ms);
    meta.set_format(proto::sensor_info::AudioFrameMeta::PCM_S16LE);
    meta.set_sample_rate(16000);
    meta.set_channels(1);
    return meta;
}

static void time_contract() {
    common::FramePool pool("time-contract", 3072, 4);
    auto last = pool.attachSubscriber();
    pcr02::CaptureTime boundary(pool);
    pcr02::CaptureRing queue;
    auto id = queue.begin();
    auto check = [&](auto meta, bool accept) {
        auto slot = pool.acquire(1280);
        CHECK(slot);
        std::memset(pool.payloadPtr(slot), 0, 1280);
        slot->meta_size = meta.ByteSizeLong();
        CHECK(slot->meta_size <= sizeof slot->meta_inline);
        CHECK(meta.SerializeToArray(slot->meta_inline, slot->meta_size));
        pool.commit(slot);
        auto view = pool.tryAcquireNext(last);
        CHECK(view.valid());
        last = view.seq();
        CHECK(boundary.offer(view, queue, 1080) == accept);
    };
    CHECK(boundary.resume(id, 1000));
    check(audio_meta(1, 0), false);
    check(audio_meta(2, 999), false);
    check(audio_meta(3, 1000), false);
    check(audio_meta(4, 1001), true);
    check(audio_meta(5, 1080), true);
    check(audio_meta(6, 1081), false);
    check(audio_meta(7, UINT64_MAX), false);
    auto bad = audio_meta(8, 1050);
    bad.set_sample_rate(8000);
    check(bad, false);
    check(proto::sensor_info::AudioFrameMeta{}, false);
    boundary.pause();
    check(audio_meta(10, 1040), false);
    CHECK(!boundary.resume(id, 0));
    check(audio_meta(11, 1040), false);
    CHECK(queue.stats().accepted == 2);
    pool.unsubscribe(last);
    CHECK(!pool.subscriberCount() && !pool.forcedReclaimCount());
}

// Delay poll dispatch at two known points inside the synthetic words. Compare
// real AiAudioCapture against a parallel subscriber retaining FrameView::seq.
static void boundary_test(common::ShmPublisher &pub, bool timed) {
    using Ring = pcr02::CaptureRing;
    constexpr auto cfg = common::kShmAudioPcmConfig;
    const auto &name = common::ChannelList::channel_audio_pcm_;
    auto pool = common::FramePoolRegistry::instance().attach(name);
    CHECK(pool && cfg.queue_size == 4);
    auto &capture = AiAudioCapture::getInstance();
    CHECK(!capture.init());
    using Bytes = std::vector<unsigned char>;
    Bytes expected, raw, filtered;
#ifdef PCR02_CAPTURE_CUT
    constexpr size_t pending = 0;
    const size_t delayedRejected = timed ? 1 : 0;
    if (timed) testCaptureNowMs.store(999);
#else
    constexpr size_t pending = 2;
    constexpr size_t delayedRejected = 0;
#endif
    auto attach = [&] {
        capture.setCallback([&](const void *data, size_t n) {
            auto p = static_cast<const unsigned char *>(data);
            raw.insert(raw.end(), p, p + n);
        });
        capture.start();
    };
    attach();
    Ring queue;
    auto id = queue.begin();
    pcr02::CaptureBoundary boundary(*pool);
    pcr02::CaptureTime time_boundary(*pool);
    if (timed) CHECK(time_boundary.resume(id, 999));
    else boundary.resume(id);
    std::mutex lock;
    std::condition_variable cv;
    uint64_t held = 0, released = 0;
    auto gate = [](uint64_t seq) { return seq == 12 || seq == 114; };
    auto observer = std::make_unique<common::ShmSubscriber>(
        name, cfg.max_payload, cfg.queue_size,
        [&](const common::FrameView &view, const uint8_t *, size_t) {
            if (gate(view.seq())) {
                std::unique_lock<std::mutex> lk(lock);
                held = view.seq();
                cv.notify_all();
                CHECK(cv.wait_for(lk, 5s, [&] { return released == view.seq(); }));
            }
            const bool accepted = timed ? time_boundary.offer(view, queue, 1000 + view.seq()*40)
                                        : boundary.offer(view, queue);
            if (accepted) {
                Ring::Item item;
                CHECK(queue.take(item));
                CHECK(queue.commit(item, [&](auto, const auto &pcm) {
                    filtered.insert(filtered.end(), pcm.begin(), pcm.end());
                }));
            }
        });
    CHECK(pub.subscriberCount() == 3);
    Ring::Frame frame{};
    size_t seq = 0, start = 0, old = 0, leaked = 0;
    auto origin = std::chrono::steady_clock::now();
    while (size_t n = std::fread(frame.data(), 1, frame.size(), stdin)) {
        CHECK(n == frame.size());
        std::this_thread::sleep_until(origin + 40ms * seq);
        ++seq;
#ifdef PCR02_CAPTURE_CUT
        if (timed) testCaptureNowMs.store(1000 + seq*40 + 5);
#endif
        expected.insert(expected.end(), frame.begin(), frame.end());
        common::FrameSlot *slot = nullptr;
        auto p = pub.acquire(n, &slot);
        CHECK(p && slot);
        std::memcpy(p, frame.data(), n);
        // Synthetic monotonic PTS. Frame 15/117 began 5 ms before the new
        // session, but is committed after resume. Its successor is fresh.
        pub.commit(slot, audio_meta(seq, 1000 + (seq - 1)*40));
        if (gate(seq)) {
            std::unique_lock<std::mutex> lk(lock);
            CHECK(cv.wait_for(lk, 5s, [&] { return held == seq; }));
        } else if (gate(seq - 1)) {
#ifdef PCR02_CAPTURE_DISPATCH
            drain_dispatch();
#endif
            capture.stop();
            capture.setCallback({});
            boundary.pause();
            time_boundary.pause();
            queue.end(id);
        } else if (gate(seq - 2)) {
            // The gate holds the poll thread. No frame published after it
            // can have been consumed by either audio callback yet.
            if (start) {
                CHECK(filtered == Bytes(expected.begin() + start + (timed ? n : 0), expected.begin() + old - n));
                CHECK(raw == Bytes(expected.begin() + start + delayedRejected*n - pending*n, expected.begin() + old));
                leaked += pending;
            }
            raw.clear();
            filtered.clear();
            start = expected.size();
            id = queue.begin();
            CHECK(id);
            if (timed) CHECK(time_boundary.resume(id, 1000 + seq*40 + 5));
            else boundary.resume(id);
            attach();
            CHECK(pub.subscriberCount() == 3);
        } else if (gate(seq - 3)) {
            std::lock_guard<std::mutex> lk(lock);
            released = seq - 3;
            cv.notify_all();
        }
        if (gate(seq)) old = expected.size();
    }
    CHECK(seq > 118 && !std::ferror(stdin));
    frame.fill(0);
    publish(pub, frame.data(), frame.size(), audio_meta(seq + 1, 1000 + seq*40));
    expected.insert(expected.end(), frame.begin(), frame.end());
    wait_bytes(expected.size());
#ifdef PCR02_CAPTURE_DISPATCH
    drain_dispatch();
#endif
    capture.stop();
    capture.setCallback({});
    capture.deinit();
    observer.reset();
    boundary.pause();
    time_boundary.pause();
    queue.close();
    CHECK(filtered == Bytes(expected.begin() + start + (timed ? frame.size() : 0), expected.end()));
    CHECK(raw == Bytes(expected.begin() + start + delayedRejected*frame.size() - pending*frame.size(), expected.end()));
    leaked += pending;
    CHECK(!wakeup_module_deinit() && !registered && pub.subscriberCount() == 1);
    CHECK(forwarded == expected && !pub.forcedReclaimCount());
    const auto stats = queue.stats();
    CHECK(!stats.full && !stats.invalid && stats.delivered == seq + 1 - (timed ? 8 : 6));
    std::fprintf(stderr, "switches=2 raw_preboundary=%zu raw_delayed=%zu filtered_preboundary=0 delivered=%zu\n",
                 leaked, 2*(1-delayedRejected), stats.delivered);
}

// Host experiment only. Keep both real subscribers on the same PCM pool.
#include "ai_audio_capture.h"
#include <array>
#include "capture_ring.hpp"
#ifdef PCR02_SEND_PROBE
#include "native_send.inc"
void reconnectStart(bool);
void reconnectFrame(const void *, size_t);
void reconnectFinish(const std::vector<unsigned char> &);
#endif
#if defined(PCR02_SEND_PROBE) || defined(PCR02_CAPTURE_DISPATCH)
#include "media_poller_thread.h"

static void await_capture_registration() {
    auto pool = common::FramePoolRegistry::instance().attach(common::ChannelList::channel_audio_pcm_);
    CHECK(pool);
    auto &poller = common::MediaPollerThread::instance();
    auto token = poller.addFd(pool->eventfd(), [] {});
    CHECK(token);
    poller.removeFd(token);
}

#endif
#ifdef PCR02_SEND_PROBE
static void reconnect_test(common::ShmPublisher &pub, bool guarded) {
    auto &capture = AiAudioCapture::getInstance();
    CHECK(!capture.init());
    reconnectStart(guarded);
    capture.setCallback(reconnectFrame);
    capture.start();
    CHECK(pub.subscriberCount() == 2);
    // This lockstep test cannot rely on the next publish to wake an
    // asynchronously registered handler. Drain earlier adds on this fd's
    // worker using a private token. Neither real subscriber is removed.
    await_capture_registration();
    std::array<unsigned char,1280> frame{};
    std::vector<unsigned char> expected;
    auto feed = [&] {
        publish(pub,frame.data(),frame.size());
        expected.insert(expected.end(),frame.begin(),frame.end());
        wait_bytes(expected.size());
    };
    while (size_t n = std::fread(frame.data(),1,frame.size(),stdin)) {
        CHECK(n == frame.size());
        feed();
    }
    CHECK(!std::ferror(stdin) && frame.back() == 1);
    frame.fill(0);
    feed();
    capture.stop();
    capture.setCallback({});
    capture.deinit();
    CHECK(!wakeup_module_deinit() && !registered && pub.subscriberCount() == 1);
    CHECK(forwarded == expected && !pub.forcedReclaimCount());
    reconnectFinish(expected);
}
#endif

#ifdef PCR02_CAPTURE_DISPATCH
static void drain_dispatch();
#endif
static void capture_test(common::ShmPublisher &pub, const std::string &mode) {
    using Frame = std::array<unsigned char, 1280>;
    const bool switching = mode == "session";
    const bool queued = mode == "async" || mode == "overflow" || switching;
#ifdef PCR02_SEND_PROBE
    const bool limited = mode == "limited";
    const bool unlocked = mode == "unlocked" || mode == "long" || limited;
    const bool sending = mode == "locked" || unlocked;
#else
    constexpr bool sending = false;
#endif
    CHECK(queued || mode == "direct" || mode == "blocked" || sending);
    const bool extended = mode == "overflow" || mode == "limited" || mode == "long";
    const size_t stall = switching ? 76 : extended ? 36 : 28;
    auto &capture = AiAudioCapture::getInstance();
    CHECK(!capture.init());
    std::mutex mutex;
    std::condition_variable cv;
    bool released = mode == "direct", started = false;
    pcr02::CaptureRing queue;
    auto session = queue.begin();
    std::vector<unsigned char> received, expected;
    size_t missed = 0;
    auto delay = [&] {
        std::unique_lock<std::mutex> lock(mutex);
        started = true;
        cv.notify_all();
        CHECK(cv.wait_for(lock, 5s, [&] { return released; }));
    };
    std::thread worker;
#ifdef PCR02_SEND_PROBE
    if (sending) {
        wsprobe::check_contract(unlocked);
        wsprobe::AiWebSocketManager::getInstance().m_client.bounded = limited;
        worker = std::thread(wsprobe::service, unlocked);
    }
#endif
    if (queued) worker = std::thread([&] {
        pcr02::CaptureRing::Item item;
        while (queue.take(item)) {
            delay();
            queue.commit(item, [&](auto id, const Frame &pcm) {
                CHECK(!switching || id == 2);
                CHECK(received.size() + pcm.size() <= received.capacity());
                received.insert(received.end(), pcm.begin(), pcm.end());
            });
            cv.notify_all();
        }
    });
    received.reserve(1280 * 256);
    auto attach = [&] {
#ifdef PCR02_SEND_PROBE
        if (sending) {
            capture.setCallback(limited ? wsprobe::limitedCapture : wsprobe::onAudioCaptured);
            return;
        }
#endif
        capture.setCallback([&, session](const void *data, size_t size) {
            CHECK(size == 1280);
            if (queued) {
                queue.push(session, data, size);
            } else {
                delay();
                auto p = static_cast<const unsigned char *>(data);
                received.insert(received.end(), p, p + size);
            }
        });
    };
    attach();
    capture.start();
    CHECK(pub.subscriberCount() == 2);
    Frame frame{};
    auto origin = std::chrono::steady_clock::now();
    size_t count = 0;
    while (size_t n = std::fread(frame.data(), 1, frame.size(), stdin)) {
        CHECK(n == frame.size());
        std::this_thread::sleep_until(origin + 40ms * count);
        if (switching && count == 64) {
            capture.stop();
            capture.setCallback({});
            queue.end(session);
        }
        if (switching && count == 68) {
            session = queue.begin();
            CHECK(session == 2);
            attach();
            capture.start();
            CHECK(pub.subscriberCount() == 2);
        }
#ifdef PCR02_SEND_PROBE
        if (sending && count == stall) wsprobe::release(unlocked);
        else
#endif
        if (count == stall) {
            std::lock_guard<std::mutex> lock(mutex);
            CHECK(started);
            released = true;
            cv.notify_all();
        }
        expected.insert(expected.end(), frame.begin(), frame.end());
        common::FrameSlot *slot = nullptr;
        if (switching && (count == 63 || count == 67)) {
            publish(pub, frame.data(), n);
        } else if (auto dst = pub.acquire(n, &slot)) {
            std::memcpy(dst, frame.data(), n);
            pub.commit(slot, proto::sensor_info::AudioFrameMeta{});
        } else ++missed;
        // addFd is asynchronous. Keep publishing even before the first callback.
        ++count;
    }
    CHECK(!std::ferror(stdin) && count > stall + 5);
    // Unique trailing probe, also present in the direct decoder control.
    CHECK(frame.back() == 1);
    size_t marker_end;
    {
        std::unique_lock<std::mutex> lock(guard);
        CHECK(notified.wait_for(lock, 5s, [&] {
            return forwarded.size() >= frame.size() &&
                !std::memcmp(forwarded.data() + forwarded.size() - frame.size(), frame.data(), frame.size());
        }));
        marker_end = forwarded.size();
    }
    // Fence both subscribers before detaching the capture callback.
    frame.fill(0);
    publish(pub, frame.data(), frame.size());
    expected.insert(expected.end(), frame.begin(), frame.end());
#ifdef PCR02_CAPTURE_DISPATCH
    drain_dispatch();
#endif
    capture.stop();
    capture.setCallback({});
    capture.deinit();
    if (queued) {
        auto until = std::chrono::steady_clock::now() + 5s;
        for (;;) {
            const auto s = queue.stats();
            if (s.accepted == s.flushed + s.stale + s.delivered) break;
            CHECK(std::chrono::steady_clock::now() < until);
            std::this_thread::sleep_for(100us);
        }
    }
    queue.close();
#ifdef PCR02_SEND_PROBE
    if (sending) {
        wsprobe::finish(worker, received);
        std::fprintf(stderr, "pending_at_release=%d refused=%zu\n", unlocked ? int(wsprobe::peak) : -1,
                     wsprobe::AiWebSocketManager::getInstance().m_client.refused);
    }
#endif
    if (worker.joinable()) worker.join();
    const auto stats = queue.stats();
    const auto peak = stats.peak, dropped = stats.full;
    CHECK(!stats.invalid);
    wait_bytes(marker_end + frame.size());
    CHECK(!wakeup_module_deinit() && !registered && pub.subscriberCount() == 1);
#ifdef PCR02_CAPTURE_DISPATCH
    if (mode == "blocked") CHECK(forwarded == expected && received == expected);
#endif
    if (mode != "blocked" && mode != "locked") {
        CHECK(!missed && !pub.forcedReclaimCount() && forwarded == expected);
#ifdef PCR02_SEND_PROBE
        if (limited) {
            const auto refused = wsprobe::AiWebSocketManager::getInstance().m_client.refused;
            CHECK(wsprobe::peak == 32 && refused > 0 && refused <= stall);
            auto kept = expected;
            kept.erase(kept.begin() + 32*1280, kept.begin() + (32+refused)*1280);
            CHECK(received == kept);
        } else
#endif
        if (mode == "overflow") CHECK(peak == 32 && dropped && received.size() + dropped * 1280 == expected.size());
        else if (switching) {
            CHECK(peak == 32 && dropped == 31 && stats.flushed == 32 && stats.stale == 1);
            CHECK(received == std::vector<unsigned char>(expected.begin() + 68 * 1280, expected.end()));
            std::fprintf(stderr, "flushed=%zu stale=%zu delivered=%zu\n", stats.flushed, stats.stale, stats.delivered);
        } else CHECK(!dropped && received == expected);
    }
    std::fprintf(stderr, "input=%zu capture=%zu peak=%zu dropped=%zu missed=%zu reclaimed=%zu\n",
        expected.size(), received.size(), peak, dropped, missed, size_t(pub.forcedReclaimCount()));
}

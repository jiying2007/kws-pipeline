#include "capture_dispatch.hpp"
pcr02::CaptureDispatch &captureDispatch();

static void drain_dispatch() {
    const auto until = std::chrono::steady_clock::now() + 5s;
    for (;;) {
        auto stats = captureDispatch().stats();
        if (stats.finished + stats.flushed == stats.accepted) return;
        CHECK(std::chrono::steady_clock::now() < until);
        std::this_thread::sleep_for(100us);
    }
}

static void dispatch_test(common::ShmPublisher &pub, const std::string &mode) {
    if (mode == "dispatch-paced") {
        // Same non-lockstep publisher and callback as the synchronous control.
        capture_test(pub, "blocked");
        auto s = captureDispatch().stats();
        CHECK(!s.full && !s.invalid && !s.flushed && s.finished * 1280 == forwarded.size());
        std::fprintf(stderr, "flushed=%zu dispatch_peak=%zu\n", s.flushed, s.peak);
        return;
    }
    const bool overflow = mode == "dispatch-overflow", session = mode == "dispatch-session";
    CHECK(overflow || session || mode == "dispatch-slow");
    std::array<unsigned char, 1280> frame{};
    std::vector<unsigned char> input, expected, received;
    while (auto n = std::fread(frame.data(), 1, frame.size(), stdin)) {
        CHECK(n == frame.size());
        input.insert(input.end(), frame.begin(), frame.end());
    }
    CHECK(std::feof(stdin) && input.size() > 36 * frame.size());
    input.resize(input.size() + frame.size());
    std::mutex mutex;
    std::condition_variable cv;
    bool waiting = false, released = false;
    auto &capture = AiAudioCapture::getInstance();
    CHECK(!capture.init());
    capture.setCallback([&](const void *pcm, size_t n) {
        std::unique_lock<std::mutex> lock(mutex);
        waiting = true;
        cv.notify_one();
        CHECK(cv.wait_for(lock, 10s, [&] { return released; }));
        const auto *p = static_cast<const unsigned char *>(pcm);
        received.insert(received.end(), p, p+n);
    });
    capture.start();
    CHECK(pub.subscriberCount() == 2);
    await_capture_registration();
    auto origin = std::chrono::steady_clock::now();
    for (size_t i = 0; i < input.size()/frame.size(); ++i) {
        std::this_thread::sleep_until(origin + i * 40ms);
        if (session && i == 28) capture.stop();
        if (i == (overflow ? 36u : session ? 32u : 28u)) {
            if (session) capture.start();
            {
                std::lock_guard<std::mutex> lock(mutex);
                released = true;
                cv.notify_one();
            }
            drain_dispatch();
        }
        const auto *p = input.data() + i * frame.size();
        publish(pub, p, frame.size());
        wait_bytes((i+1)*frame.size());
        if (!i) {
            std::unique_lock<std::mutex> lock(mutex);
            CHECK(cv.wait_for(lock, 5s, [&] { return waiting; }));
        }
        if (!(session && i && i < 32) && !(overflow && i >= 33 && i < 36))
            expected.insert(expected.end(), p, p + frame.size());
    }
    drain_dispatch();
    capture.stop();
    capture.setCallback({});
    capture.deinit();
    CHECK(!wakeup_module_deinit() && !registered && pub.subscriberCount() == 1);
    auto s = captureDispatch().stats();
    CHECK(!pub.forcedReclaimCount() && forwarded == input && received == expected);
    CHECK(!s.invalid && s.finished * frame.size() == received.size());
    CHECK(s.peak == (overflow ? 32u : 27u) && s.bytes_peak == s.peak * frame.size());
    CHECK(s.full == (overflow ? 3u : 0u) && s.flushed == (session ? 27u : 0u));
    std::fprintf(stderr, "input=%zu capture=%zu peak=%zu dropped=%zu flushed=%zu reclaimed=%zu\n",
        input.size(), received.size(), s.peak, s.full, s.flushed, size_t(pub.forcedReclaimCount()));
}

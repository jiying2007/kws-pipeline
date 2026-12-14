// Deterministic shared PCM replay with capture registration and reconnect.
#include <algorithm>
uint64_t handoffTicket();
void handoffSubmit(uint64_t, const void *, size_t);
void handoffDisconnect(size_t);
void handoffReconnect(size_t);
void handoffFlush(size_t);
void handoffCheck(size_t, const unsigned char *, size_t, bool, bool);
void fixedStart();
void fixedReport();

static void handoff_test(common::ShmPublisher &pub, const std::string &mode) {
    const bool stalled = mode == "stalled";
    const bool fixed = stalled || mode == "fixed";
    const bool guarded = fixed || mode == "epoch-only" || mode == "integrated";
    const bool timed = fixed || mode == "stamp-only" || mode == "integrated";
    using Frame = std::array<unsigned char,1280>;
    struct Task { uint64_t id; Frame pcm; };
    std::array<Task,4> delayed{};
    size_t queued = 0, accepted = 0, cycle = 0, total = 0;
    bool defer = false;
    std::mutex mutex;
    auto &capture = AiAudioCapture::getInstance();
    CHECK(!capture.init());
    if (fixed) fixedStart();
    reconnectStart(guarded);
    auto attach = [&] {
        capture.setCallback([&, id=handoffTicket()](const void *data, size_t n) {
            CHECK(n == sizeof(Frame));
            std::lock_guard<std::mutex> lock(mutex);
            ++accepted;
            if (!defer) {
                handoffSubmit(id,data,n);
                return;
            }
            CHECK(queued < delayed.size());
            auto &task = delayed[queued++];
            task.id = id;
            std::memcpy(task.pcm.data(),data,n);
        });
        capture.start();
        CHECK(pub.subscriberCount() == 2 && capture.isCapturing());
    };
    testCaptureNowMs.store(timed ? 999 : 0);
    attach();
    await_capture_registration();
    Frame frame{};
    std::vector<unsigned char> stream;
    uint64_t cut = 0;
    while (size_t n = std::fread(frame.data(),1,frame.size(),stdin)) {
        CHECK(n == frame.size());
        const size_t index = stream.size()/n;
        const uint64_t now = 1040 + total*40;
        if (index == 24) {
            std::lock_guard<std::mutex> lock(mutex);
            defer = true;
        } else if (index == 28) {
            capture.stop();
            capture.setCallback({});
            CHECK(queued == delayed.size() && accepted == 28);
            handoffDisconnect(cycle);
        } else if (index == 32) {
            CHECK(pub.subscriberCount() == 2 && !capture.isCapturing());
            handoffReconnect(cycle);
            cut = now-40;
            testCaptureNowMs.store(timed ? cut : 0);
            defer = false;
            attach();
            for (const auto &task : delayed)
                handoffSubmit(task.id,task.pcm.data(),task.pcm.size());
            queued = 0;
            handoffFlush(cycle);
        }
        testCaptureNowMs.store(timed ? now : 0);
        auto meta = audio_meta(total+1,now-40);
        if (index == 32) meta.set_timestamp_ms(cut-1);
        if (index == 33) meta.set_timestamp_ms(cut);
        if (index == 34) meta.set_timestamp_ms(now+1);
        if (index == 35) meta.Clear();
        publish(pub,frame.data(),n,meta);
        stream.insert(stream.end(),frame.begin(),frame.end());
        ++total;
        wait_bytes(total*n);
        {
            std::lock_guard<std::mutex> lock(mutex);
            const bool paused = index >= 28 && index < 32;
            const bool filtered = timed && index >= 32 && index < 36;
            const auto seen = index < 28 ? index+1 : paused || filtered ? 28 :
                              index+1-(timed ? 8 : 4);
            CHECK(accepted == seen);
            if (index >= 32 && !stalled) handoffFlush(cycle);
        }
        // Unique end marker inserted by the Python driver, then one silent frame.
        if (index && stream[index*n-1] == 1 &&
            std::all_of(frame.begin(),frame.end(),[](auto v) { return v == 0; })) {
            static const unsigned char marker[] = {2,0,4,0,3,0,0,1};
            const auto end = stream.begin()+index*n;
            if (!std::equal(marker,marker+sizeof marker,end-sizeof marker) ||
                !std::all_of(end-n,end-sizeof marker,[](auto v) { return v == 0; })) continue;
            CHECK(index > 36 && cycle < 64);
            CHECK(!std::memcmp(forwarded.data()+total*n-stream.size(),stream.data(),stream.size()));
            if (stalled) {
                CHECK(index+1 > 36+32);
                handoffFlush(cycle);
            }
            handoffCheck(cycle,stream.data(),index+1,timed,stalled);
            ++cycle;
            stream.clear();
            std::lock_guard<std::mutex> lock(mutex);
            accepted = 0;
        }
    }
    CHECK(!std::ferror(stdin) && stream.empty() && cycle);
    capture.stop();
    capture.setCallback({});
    capture.deinit();
    CHECK(!wakeup_module_deinit() && !registered && pub.subscriberCount() == 1);
    CHECK(!pub.forcedReclaimCount() && forwarded.size() == total*frame.size());
    if (fixed) fixedReport();
    std::fprintf(stderr,"cycles=%zu queued_old=%zu delayed_old=%zu invalid_time=%zu offline=%zu fresh=%zu\n",
                 cycle,guarded ? 0 : 24*cycle,guarded ? 0 : 4*cycle,
                 timed ? 0 : 4*cycle,4*cycle,stalled ? 32*cycle : total-36*cycle);
}

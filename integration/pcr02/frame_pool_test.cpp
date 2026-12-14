/* Independent host test. Link the actual PCR02 FramePool, not a queue mock. */
#include "pcr02_stream.h"
#include "frame_pool.h"
#include "capture_boundary.hpp"
#include <atomic>
#include <thread>
#include "shm_channel_config.h"
#include "log/logger.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

// No product logger or transport service is started in this test.
namespace common {
bool ShouldLog(spdlog::level::level_enum) { return false; }
std::shared_ptr<spdlog::logger> GetLogger(const std::string &) { return {}; }
}

#define CHECK(test) do { if (!(test)) { std::fprintf(stderr, "failed line %d\n", __LINE__); std::exit(1); } } while (0)
static constexpr auto cfg = common::kShmAudioPcmConfig;
static_assert(cfg.queue_size == 4 && cfg.max_payload == 3072);
static unsigned char silence[1280];
static void unexpected(void *, const pcr02_hit *) { std::abort(); }

struct Counts {
    unsigned by_id[3]{};
};
static void count_hit(void *opaque, const pcr02_hit *hit) {
    CHECK(hit->keyword_id == 1 || hit->keyword_id == 2);
    ++static_cast<Counts *>(opaque)->by_id[hit->keyword_id];
}

// A held frame simulates an outstanding zero-copy reader. Drop one actual
// input block before commit, delivering identical surviving PCM to all SDKs.
static int compare(unsigned drop) {
    common::FramePool pool("kws-loss", cfg.max_payload, cfg.queue_size);
    uint64_t last = pool.attachSubscriber();
    std::vector<common::FrameView> held;
    Counts baseline, guarded, padded;
    pcr02_gap_state fill{};
    auto *plain = pcr02_open(count_hit, &baseline);
    auto *checked = pcr02_open(count_hit, &guarded);
    auto *recovery = pcr02_open(count_hit, &padded);
    CHECK(plain && checked && recovery);
    pcr02_cursor state{};
    unsigned frames = 0, gaps = 0, losses = 0;
    unsigned char pcm[1280];
    while (size_t n = std::fread(pcm, 1, sizeof pcm, stdin)) {
        CHECK(n == sizeof pcm);
        ++frames;
        auto *slot = pool.acquire(n);
        if (drop && frames == drop) {
            CHECK(!slot && held.size() == 4);
            held.clear();
            ++losses;
            continue;
        }
        CHECK(slot);
        std::memcpy(pool.payloadPtr(slot), pcm, n);
        const uint64_t ms = (uint64_t)(frames - 1) * 40;
        std::memcpy(slot->meta_inline, &ms, sizeof ms);
        slot->meta_size = sizeof ms;
        pool.commit(slot);
        auto view = pool.tryAcquireNext(last);
        CHECK(view.valid() && view.seq() == last + 1);
        last = view.seq();
        uint64_t capture;
        std::memcpy(&capture, view.metaInline(), sizeof capture);
        CHECK(!pcr02_feed(plain, view.data(), view.size()));
        auto gap = pcr02_feed_frame(checked, &state, last, capture, view.data(), view.size());
        CHECK(gap == (drop && frames == drop + 1 ? PCR02_CAPTURE_GAP : PCR02_CONTIGUOUS));
        if (gap == PCR02_CAPTURE_GAP) ++gaps;
        auto restored = pcr02_feed_padded(recovery, &fill, last, capture, view.data(), view.size());
        CHECK(restored == (gap == PCR02_CAPTURE_GAP ? PCR02_PADDED_GAP : PCR02_CONTIGUOUS));
        if (frames < drop && drop - frames <= 4) held.emplace_back(std::move(view));
    }
    CHECK(!std::ferror(stdin) && frames > drop && losses == (drop ? 1u : 0u) && gaps == losses);
    pool.unsubscribe(last);
    pcr02_close(plain);
    pcr02_close(checked);
    pcr02_close(recovery);
    std::printf("frames=%u lost=%u gaps=%u seq_only=%u,%u guarded=%u,%u padded=%u,%u\n",
                frames, losses, gaps, baseline.by_id[1], baseline.by_id[2],
                guarded.by_id[1], guarded.by_id[2], padded.by_id[1], padded.by_id[2]);
    return 0;
}

static void concurrent_boundary() {
    common::FramePool pool("kws-cut", cfg.max_payload, cfg.queue_size);
    auto last = pool.attachSubscriber();
    pcr02::CaptureRing ring;
    pcr02::CaptureBoundary boundary(pool);
    constexpr unsigned rounds = 10000;
    std::atomic<unsigned> request{0}, done{0};
    auto publish = [&](uint64_t index) {
        auto slot = pool.acquire(sizeof silence);
        CHECK(slot);
        std::memset(pool.payloadPtr(slot), static_cast<unsigned char>(index), sizeof silence);
        pool.commit(slot);
        return slot;
    };
    std::thread producer([&] {
        for (unsigned i = 1; i <= rounds; ++i) {
            while (request.load() < i) std::this_thread::yield();
            if (i % 3 == 0) std::this_thread::yield();
            publish(3ULL*i - 1);
            done.store(i);
        }
    });
    unsigned early = 0;
    for (unsigned i = 1; i <= rounds; ++i) {
        auto id = ring.begin();
        CHECK(id);
        auto first = publish(last + 1);
        request.store(i);
        if (i % 3 == 1) std::this_thread::yield();
        auto floor = boundary.resume(id);
        while (done.load() < i) std::this_thread::yield();
        CHECK(floor == last + 1 || floor == last + 2);
        early += floor == last + 2;
        auto third = publish(last + 3);
        CHECK(pool.subscriberCount() == 1 && first->refcount.load() == 1 && third->refcount.load() == 1);
        for (unsigned j = 0; j < 3; ++j) {
            auto view = pool.tryAcquireNext(last);
            CHECK(view.valid() && view.seq() == last + 1);
            ++last;
            CHECK(boundary.offer(view, ring) == (last > floor));
            if (last > floor) {
                pcr02::CaptureRing::Item item;
                CHECK(ring.take(item));
                CHECK(ring.commit(item, [&](auto current, const auto &pcm) {
                    CHECK(current == id && !std::memcmp(pcm.data(), view.data(), pcm.size()));
                }));
            }
        }
        CHECK(!first->refcount.load() && !third->refcount.load());
        boundary.pause();
        ring.end(id);
    }
    producer.join();
    ring.close();
    pool.unsubscribe(last);
    CHECK(!pool.subscriberCount() && !pool.forcedReclaimCount());
    CHECK(ring.stats().delivered == 2 * rounds - early);
    std::printf("commit_before=%u commit_after=%u delivered=%zu\n", early, rounds - early, ring.stats().delivered);
}

int main(int argc, char **argv) {
    if (argc == 3 && !std::strcmp(argv[1], "--drop")) {
        char *end = nullptr;
        auto frame = std::strtoul(argv[2], &end, 10);
        CHECK(*argv[2] && !*end && frame <= 1000000 && (!frame || frame >= 5));
        return compare(static_cast<unsigned>(frame));
    }
    CHECK(argc == 1);
    concurrent_boundary();
    auto *engine = pcr02_open(unexpected, nullptr);
    CHECK(engine);
    pcr02_cursor state{};
    common::FramePool pool("kws-test", cfg.max_payload, cfg.queue_size);
    uint64_t last = pool.attachSubscriber();
    auto publish = [&](uint64_t ms) {
        auto *slot = pool.acquire(sizeof silence);
        if (!slot) return false;
        std::memcpy(pool.payloadPtr(slot), silence, sizeof silence);
        std::memcpy(slot->meta_inline, &ms, sizeof ms);
        slot->meta_size = sizeof ms;
        pool.commit(slot);
        return true;
    };
    auto receive = [&](pcr02_gap expected) {
        auto view = pool.tryAcquireNext(last);
        CHECK(view.valid() && view.metaSize() == sizeof(uint64_t));
        uint64_t ms;
        std::memcpy(&ms, view.metaInline(), sizeof ms);
        CHECK(pcr02_feed_frame(engine, &state, view.seq(), ms, view.data(), view.size()) == expected);
        last = view.seq();
        return view;
    };
    CHECK(publish(0));
    receive(PCR02_CONTIGUOUS);
    for (unsigned i = 1; i <= 5; ++i) CHECK(publish(i * 40));
    CHECK(pool.forcedReclaimCount() == 1);
    receive(PCR02_SEQUENCE_GAP);
    for (unsigned i = 0; i < 3; ++i) receive(PCR02_CONTIGUOUS);
    std::vector<common::FrameView> held;
    for (unsigned i = 6; i < 10; ++i) {
        CHECK(publish(i * 40));
        held.emplace_back(receive(PCR02_CONTIGUOUS));
    }
    CHECK(!publish(400));
    held.clear();
    uint64_t before = last;
    CHECK(publish(440));
    receive(PCR02_CAPTURE_GAP);
    CHECK(last == before + 1);
    CHECK(publish(480));
    receive(PCR02_CONTIGUOUS);
    pool.unsubscribe(last);
    CHECK(!pool.subscriberCount());
    for (uint64_t delta : {0, 19, 20, 40, 60, 61, 80}) {
        state = {12, 100, 1280};
        auto result = pcr02_feed_frame(engine, &state, 13, 100 + delta, silence, 1280);
        CHECK(result == (delta >= 20 && delta <= 60 ? PCR02_CONTIGUOUS : PCR02_CAPTURE_GAP));
    }
    CHECK(pcr02_feed_frame(engine, &state, 14, 1, silence, 1280) == PCR02_CAPTURE_GAP);
    CHECK(pcr02_feed_frame(engine, &state, 15, UINT64_MAX, silence, 1280) == PCR02_CAPTURE_GAP);
    CHECK(pcr02_feed_frame(engine, &state, 16, 81, silence, 1) == PCR02_INVALID_FRAME);
    CHECK(!state.bytes);
    for (uint64_t delta : {75, 76, 80, 84, 85, 120}) {
        pcr02_gap_state fill{{7, 100, 1280}, 0, 0};
        CHECK(pcr02_feed_padded(engine, &fill, 8, 100 + delta, silence, 1280) ==
              (delta >= 76 && delta <= 84 ? PCR02_PADDED_GAP : PCR02_CAPTURE_GAP));
    }
    pcr02_gap_state fill{{7, 100, 1280}, 0, 0};
    CHECK(pcr02_feed_padded(engine, &fill, 9, 180, silence, 1280) == PCR02_SEQUENCE_GAP);
    CHECK(pcr02_feed_padded(engine, &fill, 10, 260, silence, 1280) == PCR02_PADDED_GAP);
    CHECK(pcr02_feed_padded(engine, &fill, 11, 340, silence, 1280) == PCR02_CAPTURE_GAP);
    CHECK(pcr02_feed_padded(engine, &fill, 12, 420, silence, 1280) == PCR02_CAPTURE_GAP);
    CHECK(pcr02_feed_padded(engine, &fill, 13, 500, silence, 640) == PCR02_CAPTURE_GAP);
    CHECK(pcr02_feed_padded(engine, &fill, 14, 580, nullptr, 1280) == PCR02_INVALID_FRAME);
    CHECK(!fill.cursor.bytes && !fill.filled);
    pcr02_close(engine);
    std::puts("forced reclaim and pre-commit loss detected");
}

#include "capture_ring.hpp"
#include <cstdio>
#include <cstdlib>
#include <thread>
#define REQUIRE(x) do { if (!(x)) std::abort(); } while (0)

using Ring = pcr02::CaptureRing;
static_assert(sizeof(Ring) <= 42 * 1024, "unexpected queue growth");
int main() {
    Ring ring;
    Ring::Frame frame{};
    Ring::Item delayed{}, current{};
    for (unsigned i = 0; i < 1000; ++i) {
        auto old = ring.begin();
        REQUIRE(old && !ring.begin());
        REQUIRE(!ring.push(old, nullptr, frame.size()));
        REQUIRE(!ring.push(old, frame.data(), frame.size() - 1));
        for (int j = 0; j < 128; ++j)
            REQUIRE(ring.push(old, frame.data(), frame.size()) == (j < 32));
        REQUIRE(ring.take(delayed));
        ring.end(old);
        auto fresh = ring.begin();
        REQUIRE(fresh && old != fresh);
        ring.end(old);
        REQUIRE(!ring.push(old, frame.data(), frame.size()));
        REQUIRE(!ring.commit(delayed, [](auto, auto &) { std::abort(); }));
        for (int j = 0; j < 100; ++j) {
            frame.fill(static_cast<unsigned char>(j));
            REQUIRE(ring.push(fresh, frame.data(), frame.size()));
            frame.fill(255);
            REQUIRE(ring.take(current));
            REQUIRE(ring.commit(current, [&](auto id, const auto &pcm) {
                REQUIRE(id == fresh);
                for (auto sample : pcm) REQUIRE(sample == j);
            }));
        }
        ring.end(fresh);
    }
    const auto s = ring.stats();
    REQUIRE(s.peak == 32 && s.full == 96000 && s.stale == 1000 && s.invalid == 3000);
    REQUIRE(s.accepted == 132000 && s.flushed == 31000 && s.delivered == 100000);
    std::thread waiter([&] { REQUIRE(!ring.take(current)); });
    ring.close();
    waiter.join();
    REQUIRE(!ring.begin());
    std::printf("ring_bytes=%zu item_bytes=%zu sessions=2000\n", sizeof(Ring), sizeof(Ring::Item));
}

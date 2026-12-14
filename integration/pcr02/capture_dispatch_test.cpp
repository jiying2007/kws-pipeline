#include "capture_dispatch.hpp"
#include <cstdlib>
#include <future>
#include <vector>
#define REQUIRE(expr) do { if (!(expr)) std::abort(); } while (0)
using namespace std::chrono_literals;

int main() {
    pcr02::CaptureDispatch q;
    std::array<unsigned char, 3073> pcm{};
    std::promise<void> entered, release;
    auto resume = release.get_future();
    std::vector<unsigned char> actual, expected;
    auto sink = [&](uint64_t id, const void *buf, size_t n) {
        if (id == 1) {
            entered.set_value();
            REQUIRE(resume.wait_for(3s) == std::future_status::ready);
        }
        if (q.current(id)) {
            auto p = static_cast<const unsigned char *>(buf);
            actual.insert(actual.end(), p, p+n);
        }
    };
    q.open(sink);
    q.begin(9);
    REQUIRE(!q.offer(9, pcm.data(), 2) && !q.offer(10, nullptr, 2));
    REQUIRE(!q.offer(10, pcm.data(), 0) && !q.offer(10, pcm.data(), pcm.size()));
    REQUIRE(q.offer(10, pcm.data(), 1280));
    REQUIRE(entered.get_future().wait_for(3s) == std::future_status::ready);
    for (int i = 0; i < 13; ++i) REQUIRE(q.offer(11+i, pcm.data(), 3072));
    REQUIRE(q.offer(24, pcm.data(), 1024));
    REQUIRE(!q.offer(25, pcm.data(), 1));
    q.replace();
    release.set_value();
    auto wait = [&] {
        auto limit = std::chrono::steady_clock::now() + 3s;
        for (;;) {
            auto s = q.stats();
            if (s.finished + s.flushed == s.accepted) return;
            REQUIRE(std::chrono::steady_clock::now() < limit);
            std::this_thread::yield();
        }
    };
    wait();
    REQUIRE(actual.empty() && q.stats().flushed == 14 && q.stats().bytes_peak == 40960);
    for (unsigned i = 0; i < 128; ++i) {
        pcm.fill(static_cast<unsigned char>(i));
        auto n = 3072 - i;
        REQUIRE(q.offer(i+26, pcm.data(), n));
        expected.insert(expected.end(), pcm.begin(), pcm.begin()+n);
        pcm.fill(0);
        wait();
    }
    q.stop();
    REQUIRE(!q.offer(154, pcm.data(), 2));
    q.close();
    REQUIRE(actual == expected && q.stats().full == 1 && q.stats().invalid == 5);
    q.open(sink);
    q.begin(154);
    REQUIRE(q.offer(155, pcm.data(), 2));
    wait();
    q.close();
    REQUIRE(q.stats().finished == 1 && actual.size() == expected.size()+2);
}

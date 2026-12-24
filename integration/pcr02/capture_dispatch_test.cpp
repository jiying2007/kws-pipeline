#include "capture_dispatch.hpp"
#include <cstdlib>
#include <future>
#include <memory>
#include <vector>
#define REQUIRE(expr) do { if (!(expr)) std::abort(); } while (0)
using namespace std::chrono_literals;

static void test_legacy() {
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

static void test_legacy_overload() {
    struct Sink {
        std::unique_ptr<int> expected;
        std::promise<void> &received;

        void operator()(const uint64_t &id, unsigned char *&&pcm, const size_t &n) const {
            REQUIRE(id == 1 && n == 1 && *pcm == *expected);
            received.set_value();
        }
        void operator()(const uint64_t &, unsigned char *&&, const size_t &) = delete;
        void operator()(uint64_t &, unsigned char *&&, const size_t &) const = delete;
    };
    pcr02::CaptureDispatch q;
    std::promise<void> received;
    q.open(Sink{std::make_unique<int>(42), received});
    q.begin(9);
    unsigned char pcm = 42;
    REQUIRE(q.offer(10, &pcm, 1));
    REQUIRE(received.get_future().wait_for(3s) == std::future_status::ready);
    q.close();
}

// Pause the first callback to fill the queue without relying on scheduling.
static void test_stamped(bool replace_after_overflow) {
    using Dispatch = pcr02::CaptureDispatch;
    constexpr uint64_t first = 10;
    Dispatch q;
    std::array<unsigned char, 2> sample{};
    std::promise<void> entered, release;
    auto resume = release.get_future();
    struct Item {
        Dispatch::Stamp stamp;
        unsigned char byte;
        size_t size;
    };
    std::vector<Item> sent;
    q.open_stamped([&](Dispatch::Stamp stamp, const void *data, size_t size) {
        if (stamp.producer_seq == first) {
            entered.set_value();
            REQUIRE(resume.wait_for(3s) == std::future_status::ready);
        }
        if (q.current(stamp.generation))
            sent.push_back({stamp, *static_cast<const unsigned char *>(data), size});
    });
    q.begin(first - 1);
    auto offer = [&](uint64_t seq, size_t n) {
        sample[0] = static_cast<unsigned char>(seq);
        return q.offer(seq, sample.data(), n);
    };
    REQUIRE(offer(first, 2));
    REQUIRE(entered.get_future().wait_for(3s) == std::future_status::ready);
    // Arbitrary monotone publisher sequence numbers and variable packet lengths.
    for (size_t i = 1; i <= Dispatch::slots; ++i)
        REQUIRE(offer(first + 2*i, i % 2 + 1));
    REQUIRE(!offer(100, 2));
    REQUIRE(!offer(101, 1));
    if (replace_after_overflow) q.replace();
    release.set_value();
    auto drain = [&] {
        auto limit = std::chrono::steady_clock::now() + 3s;
        for (;;) {
            auto s = q.stats();
            if (s.finished + s.flushed == s.accepted) return;
            REQUIRE(std::chrono::steady_clock::now() < limit);
            std::this_thread::yield();
        }
    };
    drain();
    REQUIRE(!q.offer(102, nullptr, 2));
    REQUIRE(offer(103, 1));
    REQUIRE(offer(109, 2));
    drain();
    q.close();
    REQUIRE(q.stats().full == 2 && q.stats().invalid == 1);
    const size_t prefix = replace_after_overflow ? 0 : Dispatch::slots + 1;
    REQUIRE(sent.size() == prefix + 2);
    for (size_t i = 0; i < prefix; ++i) {
        REQUIRE(sent[i].stamp.generation == 1 && !sent[i].stamp.overflow_before);
        REQUIRE(sent[i].stamp.producer_seq == first + 2*i);
        REQUIRE(sent[i].byte == first + 2*i);
        REQUIRE(sent[i].size == (i == 0 ? 2 : i % 2 + 1));
    }
    const uint64_t generation = replace_after_overflow ? 2 : 1;
    REQUIRE(sent[prefix].stamp.generation == generation);
    REQUIRE(sent[prefix].stamp.producer_seq == 103 && sent[prefix].byte == 103);
    REQUIRE(sent[prefix].stamp.overflow_before == !replace_after_overflow);
    REQUIRE(sent[prefix].size == 1);
    REQUIRE(sent[prefix+1].stamp.generation == generation && !sent[prefix+1].stamp.overflow_before);
    REQUIRE(sent[prefix+1].stamp.producer_seq == 109 && sent[prefix+1].byte == 109);
    REQUIRE(sent[prefix+1].size == 2);
}

int main() {
    test_legacy();
    test_legacy_overload();
    test_stamped(false);
    test_stamped(true);
}

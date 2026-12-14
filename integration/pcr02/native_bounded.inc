// Deterministic backpressure, using the same input and capture gate as --pipeline.
#include "wake_queue.hpp"
namespace {
struct BoundedTest {
    virtual ~BoundedTest() = default;
    virtual void push(const unsigned char *, unsigned, std::string_view) = 0;
    virtual void consume() = 0;
    virtual void step(size_t) = 0;
    virtual void close() = 0;
    virtual void finish(const std::vector<unsigned char> &, const std::string &) = 0;
    std::mutex mutex;
    std::condition_variable changed;
    size_t trigger{}, second{}, taken{}, completed{}, produced{}, dropped{}, stale{}, gaps{};
    bool switched{}, resume{};
    std::vector<unsigned char> accepted; // Test oracle only.
    std::string retained;
    size_t backlog{};
    void reopen() {
        std::lock_guard<std::mutex> lock(mutex);
        switched = true;
        changed.notify_all();
    }
};
template<unsigned Depth>
struct QueueTrial final : BoundedTest {
    using WQ = pcr02::WakeQueueAt<Depth>;
    WQ queue;
    size_t loss() const { return backlog > Depth ? backlog - Depth : 0; }
    void close() override { queue.close(); }

    void push(const unsigned char *data, unsigned n, std::string_view event) override {
        auto result = queue.push(currentInput, produced, data, n, event);
        if (produced >= second-loss() && produced < second) {
            CHECK(result == WQ::Result::full && event.empty());
            ++dropped;
        } else CHECK(result == WQ::Result::accepted);
        ++produced;
    }

    void consume() override {
        typename WQ::Item item;
        size_t next = 0;
        while (queue.take(item)) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                taken = item.index+1;
                changed.notify_all();
                if (item.index == trigger)
                    CHECK(changed.wait_for(lock, 10s, [&] { return switched; }));
                if (item.index == second-backlog-1)
                    CHECK(changed.wait_for(lock, 10s, [&] { return resume; }));
            }
            if (item.index != next) {
                CHECK(item.index == second && item.index == next+loss());
                ++gaps;
            }
            next = item.index+1;
            bool ok = sink.deliver(item.token, [&] {
                accepted.insert(accepted.end(), item.pcm.begin(), item.pcm.begin()+item.size);
                if (item.event[0]) {
                    CHECK(item.index == second && retained.empty());
                    retained = item.event.data();
                }
            });
            CHECK(ok == (item.index != trigger));
            if (!ok) ++stale;
            std::lock_guard<std::mutex> lock(mutex);
            completed = next;
            changed.notify_all();
        }
    }

    // Called from test publisher only. Neither native callback waits for the consumer.
    void step(size_t i) override {
        std::unique_lock<std::mutex> lock(mutex);
        if (i == trigger || i == second-backlog-1) {
            CHECK(changed.wait_for(lock, 10s, [&] { return taken == i+1; }));
            return;
        }
        if (i > second-backlog-1 && i < second) return;
        if (i == second) {
            CHECK(queue.peak() == backlog-loss()+1);
            resume = true;
            changed.notify_all();
        }
        CHECK(changed.wait_for(lock, 10s, [&] { return completed == i+1; }));
    }
    void finish(const std::vector<unsigned char> &source, const std::string &json) override {
        CHECK(source.size() > second*1280 && gaps == (loss() != 0) && dropped == loss() && stale == 1);
        auto reference = source;
        reference.erase(reference.begin()+(second-loss())*1280, reference.begin()+second*1280);
        reference.erase(reference.begin()+trigger*1280, reference.begin()+(trigger+1)*1280);
        CHECK(accepted == reference && retained == json && completed == produced);
        std::fprintf(stderr, "retained_json=%s\n", retained.c_str());
        std::fprintf(stderr, "capacity depth=%u backlog=%zu queue=%zu\n", Depth, backlog, sizeof(WQ));
        std::fprintf(stderr, "bounded peak=%u full=%zu stale=%zu gaps=%zu bytes=%zu\n",
                     queue.peak(), dropped, stale, gaps, accepted.size());
    }
};
std::unique_ptr<BoundedTest> bounded;
}

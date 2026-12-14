#include "../integration/iford/frame_observer.hpp"
#include "log/logger.h"
#include <cassert>
#include <cstring>

namespace common {
bool ShouldLog(spdlog::level::level_enum) { return false; }
std::shared_ptr<spdlog::logger> GetLogger(const std::string &) { return {}; }
}

int main() {
    common::FramePool pool("iford-observer", 3072, 4);
    uint64_t last = pool.attachSubscriber();
    auto *q = obs_create();
    assert(q);
    auto post = [&](unsigned i, unsigned rate = 16000) {
        auto *slot = pool.acquire(1280);
        assert(slot);
        std::memset(pool.payloadPtr(slot), i, 1280);
        proto::sensor_info::AudioFrameMeta m;
        m.set_sample_rate(rate);
        m.set_channels(1);
        m.set_format(m.PCM_S16LE);
        m.set_timestamp_ms(i*40);
        m.set_pts_us(123);
        slot->meta_size = m.ByteSizeLong();
        assert(m.SerializeToArray(slot->meta_inline, slot->meta_size));
        pool.commit(slot);
        auto view = pool.tryAcquireNext(last);
        assert(view.valid());
        last = view.seq();
        return observe_pcm(q, view);
    };
    assert(post(0) == 0);
    obs_enable(q, 1);
    for (unsigned i = 1; i <= 4; i++) assert(post(i) == 1);
    assert(post(5) == -1);
    obs_frame f;
    for (unsigned i = 1; i <= 4; i++) {
        assert(obs_receive(q, &f) == 1 && !obs_current(q, f.generation));
        assert(f.stamp.capture_ms == 40*i && f.samples[639] == 257*i);
        assert(f.stamp.due_ns > 0 && f.stamp.due_ns != 123000);
    }
    assert(post(6) == 1 && obs_receive(q, &f) == 1 && obs_current(q, f.generation));
    assert(post(7, 8000) == -1 && !obs_current(q, f.generation));
    assert(post(8) == 1 && obs_receive(q, &f) == 1);
    assert(post(11) == 1 && !obs_current(q, f.generation));
    assert(obs_receive(q, &f) == 1);
    obs_enable(q, 0);
    assert(!obs_current(q, f.generation) && post(12) == 0);
    obs_finish(q);
    assert(obs_receive(q, &f) == 0);
    obs_destroy(q);
}

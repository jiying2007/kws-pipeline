#include "r1_sherpa_gate.h"

#include <assert.h>
#include <string.h>

enum { kPacket = R1_SHERPA_GATE_PACKET_SAMPLES, kTestCapacity = 768 };

struct r1_sherpa_worker {
    r1_sherpa_worker_stats stats;
    unsigned restarts, max_pending;
    int output_waiting;
    r1_adla_capture_span accepted[kTestCapacity];
};

static unsigned char packet_byte(uint64_t first, uint64_t origin)
{
    const unsigned index = (unsigned)((first - origin) / kPacket);
    if (origin == 3000 || origin == 3001)
        return index >= 5 && index < (origin == 3000 ? 15 : 14) ? 0 : 3;
    if (origin == 7000) return index >= 10 && index < 20 ? 0 : 3;
    return (unsigned char)(((first - origin) / kPacket * 7 + 13) % 251);
}

static int record_offer(r1_sherpa_worker *worker, const r1_adla_capture_span *span,
                        const void *pcm, size_t bytes)
{
    assert(bytes == 2 * kPacket && worker->stats.queued < kTestCapacity);
    const unsigned char expected = span->segment_origin == 7000 && worker->restarts == 2 &&
        span->first_sample < 7000 + 10 * kPacket ? 0 : packet_byte(span->first_sample, span->segment_origin);
    for (size_t i = 0; i < bytes; ++i)
        assert(((const unsigned char *)pcm)[i] == expected);
    worker->accepted[worker->stats.queued++] = *span;
    const unsigned pending = worker->stats.queued - worker->stats.processed;
    assert(pending <= R1_SHERPA_WORKER_SLOTS);
    if (pending > worker->max_pending)
        worker->max_pending = pending;
    return 0;
}

int r1_sherpa_worker_offer(r1_sherpa_worker *worker, const r1_adla_capture_span *span,
                           const void *pcm, size_t bytes)
{
    assert(worker->stats.queued);
    const r1_adla_capture_span previous = worker->accepted[worker->stats.queued - 1];
    assert(previous.segment == span->segment && previous.end_sample == span->first_sample);
    return record_offer(worker, span, pcm, bytes);
}

int r1_sherpa_worker_try_restart(r1_sherpa_worker *worker, const r1_adla_capture_span *span,
                                 const void *pcm, size_t bytes)
{
    if (worker->stats.queued != worker->stats.processed || worker->output_waiting)
        return 1;
    ++worker->restarts;
    return record_offer(worker, span, pcm, bytes);
}

r1_sherpa_worker_stats r1_sherpa_worker_get_stats(const r1_sherpa_worker *worker)
{
    return worker->stats;
}

static enum r1_sherpa_gate_result feed(r1_sherpa_gate *gate, uint64_t segment, uint64_t origin,
                                       unsigned index, int trigger)
{
    const uint64_t first = origin + index * kPacket;
    const r1_adla_capture_span span = {segment, origin, first, first + kPacket};
    unsigned char pcm[2 * kPacket];
    memset(pcm, packet_byte(first, origin), sizeof pcm);
    return r1_sherpa_gate_feed(gate, &span, pcm, sizeof pcm, trigger);
}

static void normal_and_resume(void)
{
    r1_sherpa_worker worker = {0};
    r1_sherpa_gate *gate = r1_sherpa_gate_create(&worker);
    assert(gate);
    const uint64_t origin = 77;
    worker.output_waiting = 1;
    for (unsigned i = 0; i <= 101; ++i)
        assert(feed(gate, 1, origin, i, i == 100) == R1_SHERPA_GATE_OK);
    assert(!worker.stats.queued && !worker.restarts);
    assert(r1_sherpa_gate_flush(gate) == 1);
    worker.output_waiting = 0;
    assert(feed(gate, 1, origin, 102, 0) == R1_SHERPA_GATE_OK);
    assert(worker.restarts == 1 && worker.stats.queued == R1_SHERPA_WORKER_SLOTS);
    assert(worker.accepted[0].first_sample == origin + 48 * kPacket);
    for (unsigned i = 103; i <= 182; ++i) {
        worker.stats.processed = worker.stats.queued;
        assert(feed(gate, 1, origin, i, i == 178) == R1_SHERPA_GATE_OK);
    }
    assert(worker.restarts == 1 && worker.max_pending == R1_SHERPA_WORKER_SLOTS);
    assert(worker.accepted[worker.stats.queued - 1].end_sample == origin + 183 * kPacket);
    assert(feed(gate, 1, origin, 182, 0) == R1_SHERPA_GATE_INVALID);
    assert(feed(gate, 1, origin, 184, 0) == R1_SHERPA_GATE_INVALID);
    assert(feed(gate, 2, origin + 183 * kPacket, 0, 1) == R1_SHERPA_GATE_OK);
    assert(worker.restarts == 1);
    worker.stats.processed = worker.stats.queued;
    assert(feed(gate, 2, origin + 183 * kPacket, 1, 0) == R1_SHERPA_GATE_OK);
    assert(worker.restarts == 2 && worker.accepted[worker.stats.queued - 1].segment == 2);
    r1_sherpa_gate_destroy(gate);
}

static void history_overrun_and_recovery(void)
{
    r1_sherpa_worker worker = {0};
    r1_sherpa_gate *gate = r1_sherpa_gate_create(&worker);
    assert(gate);
    unsigned lost = 0;
    for (unsigned i = 0; i < 200; ++i) {
        const int trigger = i >= 60 && i <= 140;
        const enum r1_sherpa_gate_result result = feed(gate, 1, 0, i, trigger);
        assert(result == R1_SHERPA_GATE_OK || result == R1_SHERPA_GATE_HISTORY_LOST);
        lost += result == R1_SHERPA_GATE_HISTORY_LOST;
    }
    assert(lost && worker.stats.queued == R1_SHERPA_WORKER_SLOTS);
    worker.stats.processed = worker.stats.queued;
    assert(feed(gate, 1, 0, 200, 1) == R1_SHERPA_GATE_OK);
    assert(worker.restarts == 2);
    assert(worker.accepted[R1_SHERPA_WORKER_SLOTS].first_sample == 144 * kPacket);
    worker.stats.failed = 1;
    assert(feed(gate, 1, 0, 201, 0) == R1_SHERPA_GATE_UNAVAILABLE);
    assert(r1_sherpa_gate_flush(gate) == R1_SHERPA_GATE_UNAVAILABLE);
    r1_sherpa_gate_destroy(gate);
}

static void trigger_frame_timing(void)
{
    r1_sherpa_worker worker = {0};
    r1_sherpa_gate *gate = r1_sherpa_gate_create(&worker);
    assert(gate);
    double logits[FSMN_LOGIT_COUNT];
    for (unsigned i = 0; i < FSMN_LOGIT_COUNT; ++i)
        logits[i] = -12;
    logits[0] = logits[1] = 0;
    logits[1027] = -1;
    assert(!r1_sherpa_gate_observe(gate, 0, logits));
    logits[1027] = -12;
    logits[1401] = -1;
    assert(!r1_sherpa_gate_observe(gate, 1, logits));
    assert(r1_sherpa_gate_observe(gate, 2, logits));
    assert(!r1_sherpa_gate_observe(gate, 0, logits));
    logits[1462] = 1;
    assert(r1_sherpa_gate_observe(gate, 1, logits));
    logits[1462] = -12;
    logits[2093] = -1;
    assert(!r1_sherpa_gate_observe(gate, 3, logits));
    r1_sherpa_gate_destroy(gate);
}

static void quiet_rearm(void)
{
    for (unsigned trial = 0; trial < 2; ++trial) {
        const uint64_t origin = 3000 + trial;
        const unsigned onset = trial ? 14 : 15;
        r1_sherpa_worker worker = {0};
        r1_sherpa_gate *gate = r1_sherpa_gate_create(&worker);
        assert(gate);
        for (unsigned i = 0; i < onset; ++i) {
            worker.stats.processed = worker.stats.queued;
            assert(feed(gate, 1, origin, i, i == 0) == R1_SHERPA_GATE_OK);
        }
        worker.stats.processed = worker.stats.queued;
        worker.output_waiting = 1;
        assert(feed(gate, 1, origin, onset, 0) == R1_SHERPA_GATE_OK);
        assert(worker.restarts == 1);
        assert(worker.stats.queued == onset + !!trial);
        worker.output_waiting = 0;
        assert(r1_sherpa_gate_flush(gate) == 0);
        assert(worker.restarts == 1 + !trial);
        if (!trial) {
            assert(worker.accepted[onset].first_sample == origin + 5 * kPacket);
            assert(worker.stats.queued == onset + 11);
        }
        r1_sherpa_gate_destroy(gate);
    }
}

static void mature_quiet_rearm(void)
{
    r1_sherpa_worker worker = {0};
    r1_sherpa_gate *gate = r1_sherpa_gate_create(&worker);
    assert(gate);
    const uint64_t origin = 7000;
    for (unsigned i = 0; i < 20; ++i) {
        worker.stats.processed = worker.stats.queued;
        assert(feed(gate, 1, origin, i, i == 0) == R1_SHERPA_GATE_OK);
    }
    worker.stats.processed = worker.stats.queued;
    assert(feed(gate, 1, origin, 20, 0) == R1_SHERPA_GATE_OK);
    assert(worker.restarts == 2);
    assert(worker.accepted[20].first_sample == origin + 2 * kPacket);
    assert(worker.stats.queued == 20 + R1_SHERPA_WORKER_SLOTS);
    worker.stats.processed = worker.stats.queued;
    assert(r1_sherpa_gate_flush(gate) == 0);
    assert(worker.stats.queued == 39);
    r1_sherpa_gate_destroy(gate);
}

int main(void)
{
    normal_and_resume();
    history_overrun_and_recovery();
    trigger_frame_timing();
    quiet_rearm();
    mature_quiet_rearm();
    return 0;
}

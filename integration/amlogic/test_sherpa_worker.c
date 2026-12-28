#define _POSIX_C_SOURCE 200809L
#include "r1_sherpa_worker.h"

#include <assert.h>
#include <stdatomic.h>
#include <stdio.h>
#include <time.h>

enum { kPacket = 1280, kSpeech = 30720 };

static void verify_missing_alignment_is_rejected(void)
{
    r1_review_candidate candidate = {.crop_sample = 623360, .start_sample = 625800,
        .end_sample = 634240, .ready_sample = 634240, .word = 2};
    for (unsigned i = 0; i < R1_REVIEW_PATH_GROUPS; ++i)
        candidate.paths[i] = (r1_review_path_score){-160.f, -24.f, -1};
    double probability = -1;
    assert(r1_review_quick(&candidate, &probability) == R1_REVIEW_REJECT && probability == 0);
    const r1_review_beam_path beam = {0};
    probability = -1;
    assert(r1_review_full(&candidate, &beam, 1, &probability) == R1_REVIEW_REJECT && probability == 0);
}

static void count_notification(void *opaque)
{
    atomic_uint *count = opaque;
    atomic_fetch_add_explicit(count, 1, memory_order_relaxed);
}

static void wait_empty(r1_sherpa_worker *worker)
{
    const struct timespec pause = {.tv_nsec = 1000000};
    for (unsigned t = 0; t != 4000; ++t) {
        r1_sherpa_worker_stats stats = r1_sherpa_worker_get_stats(worker);
        assert(!stats.failed);
        if (stats.queued == stats.processed)
            return;
        nanosleep(&pause, NULL);
    }
    assert(0 && "worker did not process all queued input");
}

static void offer_speech(r1_sherpa_worker *worker, const unsigned char *speech,
    uint64_t segment, uint64_t segment_origin, uint64_t first)
{
    for (size_t offset = 0; offset < kSpeech; offset += kPacket) {
        uint64_t start = first + offset / 2;
        r1_adla_capture_span span = {segment, segment_origin, start, start + kPacket / 2};
        assert(r1_sherpa_worker_offer(worker, &span, speech + offset, kPacket) == 0);
        wait_empty(worker);
    }
}

static void verify_proposal(const r1_sherpa_pcm_event *event, uint64_t segment, uint64_t first)
{
    assert(event->word == 1 && event->segment == segment && event->decision == R1_REVIEW_ACCEPT);
    assert(event->start_sample == first + 2560 && event->end_sample == first + 11520);
    assert(event->ready_sample == first + 15040);
}

#ifdef R1_ADLA_RESEARCH_SHARED_COMPACT_K1
static void verify_compact_greeting(const r1_sherpa_pcm_event *event, uint64_t segment, uint64_t first)
{
    assert(event->word == 1 && event->segment == segment && event->decision == R1_REVIEW_ACCEPT);
    assert(event->tag[0] == 'c' && event->tag[1] == '1');
    assert(event->start_sample == first + 6400 && event->end_sample == first + 12800);
    assert(event->ready_sample == first + 15040);
}
#endif

int main(int argc, char **argv)
{
    if (argc != 6) {
        fprintf(stderr, "usage: %s encoder.onnx decoder.onnx joiner.onnx tokens.txt screen32-001.pcm\n", argv[0]);
        return 2;
    }
    verify_missing_alignment_is_rejected();
    unsigned char speech[kSpeech], silence[kPacket] = {0};
    FILE *file = fopen(argv[5], "rb");
    assert(file && fread(speech, 1, sizeof speech, file) == sizeof speech);
    assert(fgetc(file) == EOF && !fclose(file));
    const SherpaOnnxKeywordSpotter *spotter = r1_sherpa_pcm_create_spotter(argv[1], argv[2], argv[3], argv[4]);
    atomic_uint notifications;
    atomic_init(&notifications, 0);
    r1_sherpa_worker *worker = r1_sherpa_worker_create(spotter, count_notification, &notifications);
    assert(worker);
    uint64_t next = 0;
    for (unsigned i = 0; i < 4096; ++i) {
        r1_adla_capture_span span = {1, 0, next, next + kPacket / 2};
        assert(r1_sherpa_worker_offer(worker, &span, silence, sizeof silence - 1) == -1);
        assert(r1_sherpa_worker_offer(worker, &span, silence, sizeof silence) >= 0);
        next = span.end_sample;
    }
    wait_empty(worker);
    r1_sherpa_worker_stats stats = r1_sherpa_worker_get_stats(worker);
    assert(stats.dropped_input && stats.queued + stats.dropped_input == 4096);
    /* Leave one captured block out even if the final burst offer succeeded. */
    next += kPacket / 2;
    uint64_t second = next + kSpeech / 2 + 317;
    offer_speech(worker, speech, 1, 0, next);
    offer_speech(worker, speech, 2, second, second);
    assert(r1_sherpa_worker_close(worker, 1) == 0);
    assert(r1_sherpa_worker_close(worker, 1) == 0);
    r1_adla_capture_span closed = {2, second, second + kSpeech / 2, second + kSpeech / 2 + kPacket / 2};
    assert(r1_sherpa_worker_offer(worker, &closed, silence, sizeof silence) == -1);
    r1_sherpa_pcm_event events[R1_SHERPA_WORKER_SLOTS];
#ifdef R1_ADLA_RESEARCH_SHARED_COMPACT_K1
    assert(r1_sherpa_worker_take(worker, events) == 4);
    assert(atomic_load(&notifications) == 4);
    verify_proposal(&events[0], 1, next);
    verify_compact_greeting(&events[1], 1, next);
    verify_proposal(&events[2], 2, second);
    verify_compact_greeting(&events[3], 2, second);
#else
    assert(r1_sherpa_worker_take(worker, events) == 2);
    assert(atomic_load(&notifications) == 2);
    verify_proposal(&events[0], 1, next);
    verify_proposal(&events[1], 2, second);
#endif
    assert(r1_sherpa_worker_take(worker, events) == 0);
    stats = r1_sherpa_worker_get_stats(worker);
    assert(stats.restarts >= 2 && !stats.dropped_results);
    r1_sherpa_worker_destroy(worker);

    worker = r1_sherpa_worker_create(spotter, NULL, NULL);
    assert(worker);
    offer_speech(worker, speech, 3, 0, 0);
    assert(r1_sherpa_worker_close(worker, 0) == 0);
    assert(r1_sherpa_worker_take(worker, events) == 0);
    r1_sherpa_worker_destroy(worker);
#ifdef R1_ADLA_RESEARCH_SHERPA_BOUNDED_GATE
    worker = r1_sherpa_worker_create(spotter, NULL, NULL);
    assert(worker);
    offer_speech(worker, speech, 1, 0, 0);
    r1_adla_capture_span rewind = {1, 0, 0, kPacket / 2};
    assert(r1_sherpa_worker_offer(worker, &rewind, speech, kPacket) == -1);
    assert(r1_sherpa_worker_try_restart(worker, &rewind, speech, kPacket) == 1);
    assert(r1_sherpa_worker_take(worker, events) > 0);
    assert(r1_sherpa_worker_try_restart(worker, &rewind, speech, kPacket) == 0);
    wait_empty(worker);
    for (size_t offset = kPacket; offset < kSpeech; offset += kPacket) {
        r1_adla_capture_span span = {1, 0, offset / 2, (offset + kPacket) / 2};
        assert(r1_sherpa_worker_offer(worker, &span, speech + offset, kPacket) == 0);
        wait_empty(worker);
    }
    assert(r1_sherpa_worker_take(worker, events) > 0);
    verify_proposal(&events[0], 1, 0);
    assert(r1_sherpa_worker_get_stats(worker).restarts == 1);
    r1_sherpa_worker_destroy(worker);
#endif
    SherpaOnnxDestroyKeywordSpotter(spotter);
    printf("overflow=%u restarts=%u, same-segment recovery, epoch and shutdown passed\n",
        stats.dropped_input, stats.restarts);
    return 0;
}

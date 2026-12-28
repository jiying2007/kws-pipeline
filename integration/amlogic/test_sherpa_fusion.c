#define _POSIX_C_SOURCE 200809L
#include "r1_sherpa_delivery.h"
#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

typedef struct {
    r1_adla_stream *native;
    uint64_t watermark;
    unsigned merged_native, merged_secondary, reviewed;
    r1_sherpa_delivery_stats delivery;
} owner;

typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    int ready;
} owner_wake;

static void notify_owner(void *arg)
{
    owner_wake *wake = arg;
    pthread_mutex_lock(&wake->mutex);
    wake->ready = 1;
    pthread_cond_signal(&wake->cond);
    pthread_mutex_unlock(&wake->mutex);
}

static int result(void *arg, const r1_candidate_event *event)
{
    owner *o = arg;
    if (event->source == R1_CANDIDATE_NATIVE)
        ++o->merged_native;
    else {
        assert(event->delivery_sample == o->watermark);
        if (o->delivery.reviewed)
            assert(event->end_sample <= o->delivery.callback_ready_sample &&
                o->delivery.callback_ready_sample <= event->delivery_sample);
        ++o->merged_secondary;
    }
    printf("event %u %u %" PRIu64 " %" PRIu64 " %" PRIu64 "\n", event->source, event->word,
        event->start_sample, event->end_sample, event->delivery_sample);
    return 0;
}

static int deliver(owner *o, const r1_sherpa_pcm_event *event, uint64_t deadline)
{
    assert(event->ready_sample <= o->watermark);
    if (event->decision != R1_REVIEW_ACCEPT)
        return 0;
    ++o->reviewed;
    r1_candidate_event e = {.segment = event->segment, .start_sample = event->start_sample,
        .end_sample = event->end_sample, .delivery_sample = event->ready_sample,
        .source = R1_CANDIDATE_SECONDARY, .word = event->word};
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
    e.evidence = r1_sherpa_candidate_evidence(event);
#endif
    int rc = r1_adla_publish_reviewed(o->native, &e, deadline);
    if (rc == R1_ADLA_SECONDARY_STALE) {
        ++o->delivery.stale;
        return FSMN_OK;
    }
    return rc;
}

static int proposal(void *arg, const r1_sherpa_pcm_event *event)
{
#ifdef R1_ADLA_RESEARCH_K2_LEXICAL
    if (event->lexical_repeat)
        fprintf(stderr, "lexical-k2 %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                event->start_sample, event->end_sample, event->ready_sample);
#endif
    return deliver(arg, event, 640);
}

static struct timespec packet_time(struct timespec start, uint64_t samples)
{
    start.tv_sec += samples / 16000;
    start.tv_nsec += (long)(samples % 16000) * 62500;
    if (start.tv_nsec >= 1000000000) {
        start.tv_nsec -= 1000000000;
        ++start.tv_sec;
    }
    return start;
}

static void pace(struct timespec deadline)
{
    int rc;
    do {
        rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &deadline, NULL);
    } while (rc == EINTR);
    assert(!rc);
}

static void pace_with_results(struct timespec deadline, owner_wake *wake, owner *o,
    r1_sherpa_worker *worker)
{
    for (;;) {
        pthread_mutex_lock(&wake->mutex);
        while (!wake->ready) {
            int rc = pthread_cond_timedwait(&wake->cond, &wake->mutex, &deadline);
            if (rc == ETIMEDOUT) {
                pthread_mutex_unlock(&wake->mutex);
                return;
            }
            assert(!rc);
        }
        wake->ready = 0;
        pthread_mutex_unlock(&wake->mutex);
        struct timespec now;
        assert(clock_gettime(CLOCK_MONOTONIC, &now) == 0);
        if (now.tv_sec > deadline.tv_sec || (now.tv_sec == deadline.tv_sec && now.tv_nsec >= deadline.tv_nsec))
            return;
        assert(r1_sherpa_deliver_pending(worker, o->native, 1920, &o->delivery) == 0);
    }
}

#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
static void verify_adjacent_repeat(void)
{
    r1_sherpa_pcm_event reviewed = {.word = 2, .relaxed_repeat = 1, .tag = "k2"};
    r1_candidate_event auxiliary = {.segment = 1, .start_sample = 170240,
        .end_sample = 182400, .delivery_sample = 186880, .word = 2,
        .source = R1_CANDIDATE_SECONDARY, .evidence = r1_sherpa_candidate_evidence(&reviewed)};
    r1_candidate_event native = {.segment = 1, .start_sample = 184320,
        .end_sample = 191280, .delivery_sample = 191360, .word = 2, .source = R1_CANDIDATE_NATIVE};
    r1_candidate_merge merge;
    const enum r1_candidate_policy policy = R1_CANDIDATE_SEPARATED_WORDS;
    assert(auxiliary.evidence == R1_CANDIDATE_RELAXED_REPEAT);
    r1_candidate_merge_reset(&merge, 1, 0);
    assert(r1_candidate_merge_offer_with_policy(&merge, &auxiliary, auxiliary.delivery_sample, policy) ==
           R1_CANDIDATE_ACCEPTED);
    assert(r1_candidate_merge_offer_with_policy(&merge, &native, native.delivery_sample, policy) ==
           R1_CANDIDATE_ACCEPTED);

    r1_candidate_merge_reset(&merge, 1, 0);
    assert(r1_candidate_merge_offer(&merge, &auxiliary, auxiliary.delivery_sample) == R1_CANDIDATE_ACCEPTED);
    assert(r1_candidate_merge_offer(&merge, &native, native.delivery_sample) == R1_CANDIDATE_SUPPRESSED);

    r1_candidate_merge_reset(&merge, 1, 0);
    assert(r1_candidate_merge_offer_with_policy(&merge, &auxiliary, auxiliary.delivery_sample, policy) ==
           R1_CANDIDATE_ACCEPTED);
    native.start_sample = auxiliary.end_sample;
    assert(r1_candidate_merge_offer_with_policy(&merge, &native, native.delivery_sample, policy) ==
           R1_CANDIDATE_SUPPRESSED);

    r1_candidate_merge_reset(&merge, 2, 200000);
    assert(r1_candidate_merge_offer_with_policy(&merge, &native, native.delivery_sample, policy) ==
           R1_CANDIDATE_INVALID);
}
#endif

#if defined(R1_ADLA_RESEARCH_SHORT_REPEAT) || defined(R1_ADLA_RESEARCH_K2_VOWEL_ANTECEDENT)
static int test_quiet_pause(void *arg, const r1_candidate_event *left, const r1_candidate_event *right)
{
    return *(const int *)arg && left->end_sample < right->start_sample;
}
#endif

#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
static void verify_short_repeat(void)
{
    const enum r1_candidate_policy policy = R1_CANDIDATE_SEPARATED_WORDS;
    const r1_candidate_event previous = {.segment = 1, .start_sample = 211200, .end_sample = 222480,
        .delivery_sample = 222720, .word = 2, .source = R1_CANDIDATE_NATIVE};
    const r1_sherpa_pcm_event reviewed = {.word = 2, .score = {.probability = .96786}, .short_repeat = 1};
    const r1_candidate_event current = {.segment = 1, .start_sample = 228480, .end_sample = 236800,
        .delivery_sample = 240640, .word = 2, .source = R1_CANDIDATE_SECONDARY,
        .evidence = r1_sherpa_candidate_evidence(&reviewed)};
    assert(current.evidence == (R1_CANDIDATE_SHORT_REPEAT | R1_CANDIDATE_VERIFIED_REPEAT));

    for (unsigned scenario = 0; scenario < 5; ++scenario) {
        r1_candidate_merge merge;
        r1_candidate_event offer = current;
        int quiet = scenario != 1;
        if (scenario == 2)
            offer.evidence = R1_CANDIDATE_VERIFIED_REPEAT;
        if (scenario == 3)
            offer.start_sample = previous.end_sample;
        r1_candidate_merge_reset(&merge, 1, 0);
        if (scenario != 4)
            assert(r1_candidate_merge_offer_with_policy(&merge, &previous, previous.delivery_sample, policy) ==
                R1_CANDIDATE_ACCEPTED);
        const enum r1_candidate_result result = r1_candidate_merge_offer_with_quiet(&merge, &offer,
            offer.delivery_sample, policy, test_quiet_pause, &quiet);
        assert(result == (scenario == 0 ? R1_CANDIDATE_ACCEPTED : R1_CANDIDATE_SUPPRESSED));
    }
}
#endif

#ifdef R1_ADLA_RESEARCH_K2_VOWEL_ANTECEDENT
static void verify_lexical_tail_after_first_word(void)
{
    const enum r1_candidate_policy policy = R1_CANDIDATE_SEPARATED_WORDS;
    const r1_sherpa_pcm_event reviewed = {.word = 2, .lexical_repeat = 1 | R1_SHERPA_LEXICAL_TAIL_SUPPORTED};
    const unsigned evidence = r1_sherpa_candidate_evidence(&reviewed);
    assert(evidence == (R1_CANDIDATE_LEXICAL_REPEAT | R1_CANDIDATE_LEXICAL_TAIL_SUPPORTED));
    const struct {
        unsigned previous_word, offer_evidence;
        uint64_t start, delivery;
        int quiet;
        enum r1_candidate_result expected;
    } cases[] = {
        {1, evidence, 14480, 25360, 1, R1_CANDIDATE_ACCEPTED},
        {1, R1_CANDIDATE_LEXICAL_REPEAT, 14480, 25360, 1, R1_CANDIDATE_SUPPRESSED},
        {1, evidence, 14480, 25360, 0, R1_CANDIDATE_SUPPRESSED},
        {1, evidence, 14479, 25360, 1, R1_CANDIDATE_SUPPRESSED},
        {1, evidence, 14480, 28801, 1, R1_CANDIDATE_SUPPRESSED},
        {2, R1_CANDIDATE_LEXICAL_REPEAT, 15520, 25360, 1, R1_CANDIDATE_ACCEPTED},
        {0, evidence, 14480, 25360, 1, R1_CANDIDATE_SUPPRESSED},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        r1_candidate_merge merge;
        const r1_candidate_event previous = {1, 0, 10000, 10560, cases[i].previous_word,
            R1_CANDIDATE_NATIVE, 0};
        const r1_candidate_event offer = {1, cases[i].start, 24000, cases[i].delivery, 2,
            R1_CANDIDATE_SECONDARY, cases[i].offer_evidence};
        int quiet = cases[i].quiet;
        r1_candidate_merge_reset(&merge, 1, 0);
        if (previous.word)
            assert(r1_candidate_merge_offer_with_policy(&merge, &previous, previous.delivery_sample, policy) ==
                R1_CANDIDATE_ACCEPTED);
        assert(r1_candidate_merge_offer_with_quiet(&merge, &offer, offer.delivery_sample,
            policy, test_quiet_pause, &quiet) == cases[i].expected);
    }
}
#endif

#ifdef R1_ADLA_RESEARCH_K1_SHORT_CHAIN
static void verify_short_greeting_chain(void)
{
    const r1_sherpa_pcm_event strong = {.word = 1, .score = {.probability = .94},
        .has_terminal = 1, .terminal = .24f};
    const r1_sherpa_pcm_event followup = {.word = 1, .score = {.probability = .91},
        .has_terminal = 1, .terminal = .04f};
    const unsigned strong_evidence = r1_sherpa_candidate_evidence(&strong);
    const unsigned followup_evidence = r1_sherpa_candidate_evidence(&followup);
    assert(strong_evidence & R1_CANDIDATE_CONFIRMED_SHORT_GREETING);
    assert(followup_evidence & R1_CANDIDATE_SHORT_GREETING_FOLLOWUP);
    assert(!(followup_evidence & R1_CANDIDATE_CONFIRMED_SHORT_GREETING));

    r1_candidate_merge merge;
    r1_candidate_merge_reset(&merge, 1, 0);
    const enum r1_candidate_policy policy = R1_CANDIDATE_SEPARATED_WORDS;
    const r1_candidate_event events[] = {
        {1, 1760, 10880, 14080, 1, R1_CANDIDATE_SECONDARY, strong_evidence},
        {1, 17600, 25920, 29440, 1, R1_CANDIDATE_SECONDARY, strong_evidence},
        {1, 32800, 40480, 44000, 1, R1_CANDIDATE_SECONDARY, followup_evidence},
        {1, 47360, 55040, 58560, 1, R1_CANDIDATE_SECONDARY, followup_evidence},
    };
    for (unsigned i = 0; i < 3; ++i)
        assert(r1_candidate_merge_offer_with_policy(&merge, &events[i], events[i].delivery_sample, policy) ==
               R1_CANDIDATE_ACCEPTED);
    assert(r1_candidate_merge_offer_with_policy(&merge, &events[3], events[3].delivery_sample, policy) ==
           R1_CANDIDATE_SUPPRESSED);

    r1_candidate_merge_reset(&merge, 1, 0);
    assert(r1_candidate_merge_offer_with_policy(&merge, &events[1], events[1].delivery_sample, policy) ==
           R1_CANDIDATE_ACCEPTED);
    assert(r1_candidate_merge_offer_with_policy(&merge, &events[2], events[2].delivery_sample, policy) ==
           R1_CANDIDATE_SUPPRESSED);
}
#endif

#ifdef R1_ADLA_RESEARCH_K1_CONFIRMED_OWNER_TICK
static void verify_confirmed_greeting_owner_tick(void)
{
    const enum r1_candidate_policy policy = R1_CANDIDATE_SEPARATED_WORDS;
    const r1_candidate_event previous = {1, 1760, 10880, 14080, 1, R1_CANDIDATE_NATIVE, 0};
    const unsigned confirmed = R1_CANDIDATE_CONFIRMED_SHORT_GREETING;
    const struct {
        uint64_t ready, delivery;
        unsigned evidence;
        enum r1_candidate_result result;
    } cases[] = {
        {30720, 30720, confirmed, R1_CANDIDATE_ACCEPTED},
        {30720, 31040, confirmed, R1_CANDIDATE_ACCEPTED},
        {30720, 31360, confirmed, R1_CANDIDATE_SUPPRESSED},
        {31040, 31040, confirmed, R1_CANDIDATE_SUPPRESSED},
        {31041, 31040, confirmed, R1_CANDIDATE_SUPPRESSED},
        {0, 31040, confirmed, R1_CANDIDATE_SUPPRESSED},
        {30720, 31040, R1_CANDIDATE_SHORT_GREETING_FOLLOWUP, R1_CANDIDATE_SUPPRESSED},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        r1_candidate_merge merge;
        const r1_candidate_event current = {1, 17600, 25920, cases[i].delivery, 1,
            R1_CANDIDATE_SECONDARY, cases[i].evidence};
        r1_candidate_merge_reset(&merge, 1, 0);
        assert(r1_candidate_merge_offer_with_policy(&merge, &previous, previous.delivery_sample, policy) ==
               R1_CANDIDATE_ACCEPTED);
        assert(r1_candidate_merge_offer_with_review_clock(&merge, &current, current.delivery_sample, policy,
            NULL, NULL, cases[i].ready) == cases[i].result);
    }
}
#endif

int main(int argc, char **argv)
{
    int valid = argc >= 7;
    int notified = 0, paced = 0, separated_words = 0;
    unsigned packet_ms = 40;
    for (int i = 7; i < argc && valid; ++i) {
        if (!separated_words && !strcmp(argv[i], "--separated-words")) {
            separated_words = 1;
        } else if (packet_ms == 40 && !strcmp(argv[i], "--packet-20ms")) {
            packet_ms = 20;
        } else if (packet_ms == 40 && !strcmp(argv[i], "--packet-10ms")) {
            packet_ms = 10;
        } else if (!paced && (!strcmp(argv[i], "--paced") || !strcmp(argv[i], "--paced-notify"))) {
            notified = !strcmp(argv[i], "--paced-notify");
            paced = 1;
        } else {
            valid = 0;
        }
    }
    if (!valid) {
        fprintf(stderr, "usage: %s native.adla frontend.f32le encoder.onnx decoder.onnx joiner.onnx tokens.txt [--paced|--paced-notify] [--separated-words] [--packet-10ms|--packet-20ms] < input.pcm\n", argv[0]);
        return 2;
    }
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
    verify_adjacent_repeat();
#endif
#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
    verify_short_repeat();
#endif
#ifdef R1_ADLA_RESEARCH_K2_VOWEL_ANTECEDENT
    verify_lexical_tail_after_first_word();
#endif
#ifdef R1_ADLA_RESEARCH_K1_SHORT_CHAIN
    verify_short_greeting_chain();
#endif
#ifdef R1_ADLA_RESEARCH_K1_CONFIRMED_OWNER_TICK
    verify_confirmed_greeting_owner_tick();
#endif
    const SherpaOnnxKeywordSpotter *spotter = r1_sherpa_pcm_create_spotter(argv[3], argv[4], argv[5], argv[6]);
    assert(spotter);
    unsigned char tables[FSMN_TABLE_BYTES];
    FILE *table = fopen(argv[2], "rb");
    assert(table && fread(tables, 1, sizeof tables, table) == sizeof tables && !fclose(table));
    owner o = {.native = r1_adla_create(argv[1], tables, sizeof tables, 0, NULL, NULL, NULL, NULL)};
    assert(o.native);
#if defined(R1_ADLA_RESEARCH_K1_FORWARD) && defined(R1_ADLA_RESEARCH_TERMINAL_PCM)
    assert(r1_adla_enable_forward_terminal_cache(o.native) == 0);
#endif
    assert(r1_adla_enable_candidate_merge(o.native, result, &o) == 0);
    assert((separated_words ? r1_adla_enable_separated_words(o.native) :
                              r1_adla_enable_separated_first_word(o.native)) == 0);
    r1_adla_capture capture = {0};
    assert(r1_adla_capture_start(&capture, o.native, 0) == 0);
    owner_wake wake = {0};
    if (notified) {
        pthread_condattr_t attr;
        assert(pthread_mutex_init(&wake.mutex, NULL) == 0);
        assert(pthread_condattr_init(&attr) == 0);
        assert(pthread_condattr_setclock(&attr, CLOCK_MONOTONIC) == 0);
        assert(pthread_cond_init(&wake.cond, &attr) == 0);
        assert(pthread_condattr_destroy(&attr) == 0);
    }
    r1_sherpa_pcm *pcm = paced ? NULL : r1_sherpa_pcm_create(spotter, 1, proposal, &o);
    r1_sherpa_worker *worker = paced ?
        r1_sherpa_worker_create(spotter, notified ? notify_owner : NULL, notified ? &wake : NULL) : NULL;
    assert(paced ? worker != NULL : pcm != NULL);
    struct timespec start;
    assert(clock_gettime(CLOCK_MONOTONIC, &start) == 0);
    unsigned char bytes[1280];
    const size_t packet_bytes = packet_ms * 16 * 2;
    uint64_t sequence = 0;
    size_t count;
    while ((count = fread(bytes, 1, packet_bytes, stdin))) {
        if (paced) {
            struct timespec deadline = packet_time(start, o.watermark + count / 2);
            if (notified)
                pace_with_results(deadline, &wake, &o, worker);
            else
                pace(deadline);
        }
        const r1_adla_capture_meta meta = {++sequence, o.watermark / 16, 16000, 1, R1_ADLA_CAPTURE_PCM_S16LE};
        r1_adla_capture_span span;
        assert(r1_adla_capture_push_with_span(&capture, &meta, bytes, count, &span) == 0);
        o.watermark = span.end_sample;
        if (paced) {
            assert(r1_sherpa_worker_offer(worker, &span, bytes, count) >= 0);
            assert(r1_sherpa_deliver_pending(worker, o.native, 1920, &o.delivery) == 0);
        } else {
            assert(r1_sherpa_pcm_push(pcm, &span, bytes, count) == 0);
        }
        if (!paced && sequence == 1) {
            assert(r1_sherpa_pcm_push(pcm, &span, bytes, count) == -1);
            r1_adla_capture_span jump = span;
            jump.first_sample += count;
            jump.end_sample += count;
            assert(r1_sherpa_pcm_push(pcm, &jump, bytes, count) == -1);
        }
    }
    assert(!ferror(stdin));
    if (paced) {
        assert(r1_sherpa_worker_close(worker, 1) == 0);
        assert(r1_sherpa_deliver_pending(worker, o.native, 1920, &o.delivery) == 0);
        r1_sherpa_worker_stats stats = r1_sherpa_worker_get_stats(worker);
        printf("queue %u %u %u %u %u %" PRIu64 "\n", stats.queued, stats.processed, stats.dropped_input,
            stats.dropped_results, stats.restarts, o.delivery.stale);
        r1_sherpa_worker_destroy(worker);
        if (notified) {
            assert(pthread_cond_destroy(&wake.cond) == 0);
            assert(pthread_mutex_destroy(&wake.mutex) == 0);
        }
    } else {
        assert(r1_sherpa_pcm_finish(pcm) == 0);
        if (o.delivery.stale)
            fprintf(stderr, "fast-stale %" PRIu64 "\n", o.delivery.stale);
    }
    r1_adla_pcm_clock clock;
    assert(r1_adla_get_pcm_clock(o.native, &clock) == 0);
    r1_candidate_event e = {.segment = clock.segment, .start_sample = clock.origin,
        .end_sample = clock.origin + 1, .delivery_sample = clock.origin + 2,
        .source = R1_CANDIDATE_SECONDARY, .word = 1};
    owner stale_probe = {.native = o.native, .watermark = clock.next_sample};
    r1_sherpa_pcm_event reviewed = {.segment = e.segment, .start_sample = e.start_sample,
        .end_sample = e.end_sample, .ready_sample = e.delivery_sample, .word = e.word,
        .decision = R1_REVIEW_ACCEPT};
    assert(deliver(&stale_probe, &reviewed, 0) == FSMN_OK);
    assert(stale_probe.delivery.stale == 1 && stale_probe.merged_secondary == 0);
    e.delivery_sample = clock.next_sample + 1;
    assert(r1_adla_publish_reviewed(o.native, &e, UINT64_MAX) == FSMN_BAD_ARGUMENT);
    assert(r1_adla_notify_gap(o.native, clock.next_sample) == 0);
    e.delivery_sample = clock.next_sample;
    assert(r1_adla_publish_reviewed(o.native, &e, UINT64_MAX) == R1_ADLA_SECONDARY_STALE);
    assert(r1_adla_destroy(o.native) == 0);
    r1_sherpa_pcm_destroy(pcm);
    SherpaOnnxDestroyKeywordSpotter(spotter);
    printf("complete %" PRIu64 " %" PRIu64 " %u %u\n", o.watermark,
        o.delivery.reviewed + o.reviewed, o.merged_native, o.merged_secondary);
    return 0;
}

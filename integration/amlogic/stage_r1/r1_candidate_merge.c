#include "r1_candidate_merge.h"

#include <string.h>
#include <stdio.h>

/* Frozen V28/V57 merge at 16 kHz. */
enum { SAME_WORD_INTERVAL = 24000, OVERLAP_SLACK = 1600 };
enum { SEPARATE_PAUSE = 4480, SEPARATE_DURATION = 9600, SEPARATE_MAX_AGE = 4800 };
#ifdef R1_ADLA_RESEARCH_K1_SHORT_CHAIN
/* Private history bit. Only a release granted by the strong short-word rule sets it. */
enum { CONFIRMED_GREETING_RELEASE = 1U << 30 };
#endif

void r1_candidate_merge_reset(r1_candidate_merge *merge, uint64_t segment, uint64_t origin)
{
    memset(merge, 0, sizeof(*merge));
    merge->segment = segment;
    merge->origin = origin;
}

static int before(const r1_candidate_event *a, const r1_candidate_event *b)
{
    if (a->delivery_sample != b->delivery_sample)
        return a->delivery_sample < b->delivery_sample;
    if (a->source != b->source)
        return a->source < b->source;
    return a->end_sample < b->end_sample;
}

static int overlaps(const r1_candidate_event *event, const r1_candidate_event *previous)
{
    if (previous->start_sample > event->end_sample)
        return 0;
    return event->start_sample <= previous->end_sample ||
           event->start_sample - previous->end_sample <= OVERLAP_SLACK;
}

static int separated_repetition(const r1_candidate_event *event, const r1_candidate_event *old,
                                enum r1_candidate_policy policy)
{
    if (policy == R1_CANDIDATE_FROZEN || event->source != R1_CANDIDATE_SECONDARY ||
        old->source != R1_CANDIDATE_NATIVE || event->start_sample < old->end_sample ||
        event->end_sample - event->start_sample < SEPARATE_DURATION ||
        event->delivery_sample - event->end_sample > SEPARATE_MAX_AGE)
        return 0;
    const uint64_t pause = event->start_sample - old->end_sample;
    if (event->word == 1)
        return pause >= SEPARATE_PAUSE;
    return policy == R1_CANDIDATE_SEPARATED_WORDS && pause > SEPARATE_PAUSE;
}

#ifdef R1_ADLA_RESEARCH_K2_LEXICAL_ANTECEDENT
static int lexical_antecedent(const r1_candidate_merge *merge, const r1_candidate_event *event,
                              r1_candidate_quiet_fn quiet, void *user)
{
    const r1_candidate_event *previous = NULL;
    for (unsigned i = 0; i < merge->used; ++i) {
        const r1_candidate_event *entry = &merge->history[i];
        if (entry->end_sample <= event->start_sample &&
            (!previous || entry->end_sample > previous->end_sample))
            previous = entry;
    }
    if (previous)
        fprintf(stderr, "v472-lex-check %u %u %u %u %llu %llu %llu %llu\n",
                previous->word, previous->source, previous->evidence, event->evidence,
                (unsigned long long)previous->end_sample, (unsigned long long)event->start_sample,
                (unsigned long long)event->end_sample, (unsigned long long)event->delivery_sample);
    if (previous && previous->word == 2 && event->start_sample >= previous->end_sample &&
        event->start_sample - previous->end_sample >= 9600 && quiet)
        fprintf(stderr, "v472-quiet-check %llu %d\n", (unsigned long long)event->end_sample,
                quiet(user, previous, event));
    return previous && previous->word == 2 &&
        event->start_sample - previous->end_sample >= SEPARATE_PAUSE &&
        (event->end_sample - previous->end_sample < SAME_WORD_INTERVAL ||
         ((event->evidence & R1_CANDIDATE_LEXICAL_TAIL_SUPPORTED) &&

          (event->start_sample - previous->end_sample >= 16000 ||
           (previous->source == R1_CANDIDATE_SECONDARY &&
            event->start_sample - previous->end_sample >= 9600 &&
            quiet && quiet(user, previous, event))) &&
          event->end_sample - event->start_sample >= SEPARATE_DURATION &&
          event->delivery_sample - event->end_sample <= SEPARATE_MAX_AGE &&
          event->end_sample - previous->end_sample < SAME_WORD_INTERVAL + SEPARATE_DURATION + SEPARATE_PAUSE));
}

#ifdef R1_ADLA_RESEARCH_K2_VOWEL_ANTECEDENT
static int lexical_after_first_word(const r1_candidate_merge *merge, const r1_candidate_event *event,
                                    r1_candidate_quiet_fn quiet, void *user)
{
    enum { MIN_LEXICAL_SPAN = 8320 };
    if (!(event->evidence & R1_CANDIDATE_LEXICAL_TAIL_SUPPORTED) || !quiet ||
        event->end_sample - event->start_sample < MIN_LEXICAL_SPAN ||
        event->delivery_sample - event->end_sample > SEPARATE_MAX_AGE)
        return 0;

    const r1_candidate_event *previous = NULL;
    for (unsigned i = 0; i < merge->used; ++i) {
        const r1_candidate_event *item = &merge->history[i];
        if (item->delivery_sample <= event->delivery_sample &&
            (!previous || item->delivery_sample > previous->delivery_sample))
            previous = item;
    }
    return previous && previous->word == 1 && previous->end_sample <= event->start_sample &&
        event->start_sample - previous->end_sample >= SEPARATE_PAUSE &&
        quiet(user, previous, event);
}
#endif
#endif

#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
enum r1_candidate_result r1_candidate_merge_offer_with_policy(r1_candidate_merge *merge,
    const r1_candidate_event *event, uint64_t available_sample, enum r1_candidate_policy policy)
{
    return r1_candidate_merge_offer_with_quiet(merge, event, available_sample, policy, NULL, NULL);
}

enum r1_candidate_result r1_candidate_merge_offer_with_quiet(r1_candidate_merge *merge,
    const r1_candidate_event *event, uint64_t available_sample, enum r1_candidate_policy policy,
    r1_candidate_quiet_fn quiet, void *user)
#ifdef R1_ADLA_RESEARCH_K1_CONFIRMED_OWNER_TICK
{
    return r1_candidate_merge_offer_with_review_clock(merge, event, available_sample, policy, quiet, user, 0);
}

enum r1_candidate_result r1_candidate_merge_offer_with_review_clock(r1_candidate_merge *merge,
    const r1_candidate_event *event, uint64_t available_sample, enum r1_candidate_policy policy,
    r1_candidate_quiet_fn quiet, void *user, uint64_t review_ready_sample)
#endif
#else
enum r1_candidate_result r1_candidate_merge_offer_with_policy(r1_candidate_merge *merge,
    const r1_candidate_event *event, uint64_t available_sample, enum r1_candidate_policy policy)
#endif
{
    if (!merge || !event || event->segment != merge->segment ||
        event->word < 1 || event->word > 2 ||
        (event->source != R1_CANDIDATE_NATIVE && event->source != R1_CANDIDATE_SECONDARY) ||
        event->start_sample < merge->origin || event->end_sample < event->start_sample ||
        event->delivery_sample < event->end_sample || event->delivery_sample > available_sample ||
        (merge->has_last && before(event, &merge->last)) ||
        (policy != R1_CANDIDATE_FROZEN && policy != R1_CANDIDATE_SEPARATED_FIRST_WORD &&
         policy != R1_CANDIDATE_SEPARATED_WORDS))
        return R1_CANDIDATE_INVALID;

#ifdef R1_ADLA_RESEARCH_K2_LEXICAL_ANTECEDENT
    if (event->evidence & R1_CANDIDATE_LEXICAL_REPEAT) {
        if (policy != R1_CANDIDATE_SEPARATED_WORDS || event->source != R1_CANDIDATE_SECONDARY ||
            event->word != 2)
            return R1_CANDIDATE_SUPPRESSED;
        if (!lexical_antecedent(merge, event, quiet, user)
#ifdef R1_ADLA_RESEARCH_K2_VOWEL_ANTECEDENT
            && !lexical_after_first_word(merge, event, quiet, user)
#endif
        ) {
            fprintf(stderr, "v472-reject lexical %u %llu %llu\n", event->evidence,
                    (unsigned long long)event->start_sample, (unsigned long long)event->end_sample);
            return R1_CANDIDATE_SUPPRESSED;
        }
    }
#endif
    merge->last = *event;
    merge->has_last = 1;
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
    int short_release = 0;
#ifdef R1_ADLA_RESEARCH_K1_SHORT_CHAIN
    unsigned greeting_release = 0;
#endif
#endif
#ifdef R1_ADLA_RESEARCH_K1_CONFIRMED_OWNER_TICK
    enum { OWNER_PACKET_SAMPLES = 320 };
    const int confirmed_review_on_time = (event->evidence & R1_CANDIDATE_CONFIRMED_SHORT_GREETING) &&
        review_ready_sample >= event->end_sample && review_ready_sample <= event->delivery_sample &&
        review_ready_sample - event->end_sample <= SEPARATE_MAX_AGE &&
        event->delivery_sample - review_ready_sample <= OWNER_PACKET_SAMPLES;
#endif
#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
    int short_repeat_confirmed = 0;
#endif
    for (unsigned i = 0; i < merge->used; ++i) {
        const r1_candidate_event *old = &merge->history[i];
        if (event->source == R1_CANDIDATE_NATIVE && old->source == R1_CANDIDATE_NATIVE)
            continue;
        int same_word = event->word == old->word;
        uint64_t end_gap = event->end_sample < old->end_sample ? old->end_sample - event->end_sample :
                                                               event->end_sample - old->end_sample;
        if ((event->source == R1_CANDIDATE_SECONDARY || same_word) && overlaps(event, old)) {
            fprintf(stderr, "v472-reject overlap %u %llu %llu %llu %llu\n", event->evidence,
                    (unsigned long long)event->start_sample, (unsigned long long)event->end_sample,
                    (unsigned long long)old->start_sample, (unsigned long long)old->end_sample);
            return R1_CANDIDATE_SUPPRESSED;
        }
        if (!same_word || end_gap >= SAME_WORD_INTERVAL || separated_repetition(event, old, policy))
            continue;
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
        if (policy == R1_CANDIDATE_SEPARATED_WORDS && event->source == R1_CANDIDATE_SECONDARY &&
            event->start_sample >= old->end_sample) {
            const uint64_t span = event->end_sample - event->start_sample;
            const uint64_t gap = event->start_sample - old->end_sample;
            const int timely = event->delivery_sample - event->end_sample <= SEPARATE_MAX_AGE;
#ifdef R1_ADLA_RESEARCH_K2_LEXICAL_RELEASE
            if (timely && event->word == 2 && (event->evidence & R1_CANDIDATE_LEXICAL_REPEAT) &&
                span >= 8320 && gap > SEPARATE_PAUSE)
                continue;
#endif
            if (timely && event->word == 1 && (event->evidence & R1_CANDIDATE_SHORT_GREETING) &&
                span >= 7680 && span < SEPARATE_DURATION && gap >= 8960 && quiet && quiet(user, old, event))
                continue;
#ifdef R1_ADLA_RESEARCH_K1_SHORT_SEPARATION
            int confirmed_timely = timely;
#ifdef R1_ADLA_RESEARCH_K1_CONFIRMED_OWNER_TICK
            confirmed_timely |= confirmed_review_on_time;
#endif
            if (confirmed_timely && event->word == 1 && (event->evidence & R1_CANDIDATE_CONFIRMED_SHORT_GREETING) &&
                span >= 7680 && span < SEPARATE_DURATION && gap > SEPARATE_PAUSE) {
#ifdef R1_ADLA_RESEARCH_K1_SHORT_CHAIN
                greeting_release = CONFIRMED_GREETING_RELEASE;
#endif
                continue;
            }
#endif
            if (timely) {
#ifdef R1_ADLA_RESEARCH_K1_SHORT_CHAIN
                if (event->word == 1 && (event->evidence & R1_CANDIDATE_SHORT_GREETING_FOLLOWUP) &&
                    (old->evidence & CONFIRMED_GREETING_RELEASE) &&
                    span >= 7680 && span < SEPARATE_DURATION && gap > SEPARATE_PAUSE)
                    continue;
#endif
#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
                const unsigned short_verified = R1_CANDIDATE_SHORT_REPEAT | R1_CANDIDATE_VERIFIED_REPEAT;
                if (event->word == 2 && old->source == R1_CANDIDATE_NATIVE &&
                    (event->evidence & short_verified) == short_verified && span >= 8320 && span < SEPARATE_DURATION &&
                    gap >= SEPARATE_PAUSE && quiet && quiet(user, old, event)) {
                    short_repeat_confirmed = 1;
                    continue;
                }
#endif
                if (event->word == 2 && (event->evidence & R1_CANDIDATE_VERIFIED_REPEAT) && span >= 8320 && gap >= 9600)
                    continue;
            }
        }
        if (policy == R1_CANDIDATE_SEPARATED_WORDS && event->word == 2 && event->source == R1_CANDIDATE_NATIVE &&
            old->source == R1_CANDIDATE_SECONDARY && (old->evidence & R1_CANDIDATE_RELAXED_REPEAT) &&
            event->start_sample >= old->end_sample && event->start_sample - old->end_sample >= 1920 &&
            event->end_sample - event->start_sample >= 6400)
            continue;
        if (!quiet || policy != R1_CANDIDATE_SEPARATED_WORDS || event->word != 1 ||
            event->start_sample < old->end_sample || event->start_sample - old->end_sample < SEPARATE_PAUSE)
            return R1_CANDIDATE_SUPPRESSED;
        const uint64_t span = event->end_sample - event->start_sample;
        const int offer_short = event->source == R1_CANDIDATE_SECONDARY &&
            (event->evidence & R1_CANDIDATE_SHORT_GREETING) &&
            span >= 7680 && span < SEPARATE_DURATION && event->delivery_sample - event->end_sample <= SEPARATE_MAX_AGE;
        const int offer_native = event->source == R1_CANDIDATE_NATIVE && (merge->short_releases & (1U << i));
        if ((!offer_short && !offer_native) || !quiet(user, old, event))
            return R1_CANDIDATE_SUPPRESSED;
        short_release |= offer_short;
#else
        return R1_CANDIDATE_SUPPRESSED;
#endif
    }

#ifdef R1_ADLA_RESEARCH_SHORT_REPEAT
    if ((event->evidence & R1_CANDIDATE_SHORT_REPEAT) && !short_repeat_confirmed)
        return R1_CANDIDATE_SUPPRESSED;
#endif
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
    merge->short_releases &= ~(1U << merge->next);
    if (short_release)
        merge->short_releases |= 1U << merge->next;
#endif
    merge->history[merge->next] = *event;
#ifdef R1_ADLA_RESEARCH_K1_SHORT_CHAIN
    merge->history[merge->next].evidence = (event->evidence & ~CONFIRMED_GREETING_RELEASE) | greeting_release;
#endif
    merge->next = (merge->next + 1) % R1_CANDIDATE_HISTORY;
    if (merge->used < R1_CANDIDATE_HISTORY)
        ++merge->used;
    return R1_CANDIDATE_ACCEPTED;
}

enum r1_candidate_result r1_candidate_merge_offer(r1_candidate_merge *merge,
    const r1_candidate_event *event, uint64_t available_sample)
{
    return r1_candidate_merge_offer_with_policy(merge, event, available_sample, R1_CANDIDATE_FROZEN);
}

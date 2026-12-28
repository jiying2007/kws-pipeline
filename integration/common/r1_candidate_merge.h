#ifndef R1_CANDIDATE_MERGE_H
#define R1_CANDIDATE_MERGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum r1_candidate_source { R1_CANDIDATE_NATIVE, R1_CANDIDATE_SECONDARY };
enum r1_candidate_result { R1_CANDIDATE_INVALID = -1, R1_CANDIDATE_SUPPRESSED, R1_CANDIDATE_ACCEPTED };
enum r1_candidate_policy {
    R1_CANDIDATE_FROZEN,
    R1_CANDIDATE_SEPARATED_FIRST_WORD,
    R1_CANDIDATE_SEPARATED_WORDS
};
enum { R1_CANDIDATE_HISTORY = 8 };

typedef struct {
    uint64_t segment;
    uint64_t start_sample, end_sample, delivery_sample;
    unsigned word;
    enum r1_candidate_source source;
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
    unsigned evidence;
#endif
} r1_candidate_event;

typedef struct {
    uint64_t segment, origin;
    r1_candidate_event history[R1_CANDIDATE_HISTORY], last;
    unsigned used, next;
    int has_last;
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
    unsigned short_releases;
#endif
} r1_candidate_merge;

#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
enum r1_candidate_evidence {
    R1_CANDIDATE_SHORT_GREETING = 1u << 0,
    R1_CANDIDATE_RELAXED_REPEAT = 1u << 1,
    R1_CANDIDATE_VERIFIED_REPEAT = 1u << 2,
    R1_CANDIDATE_SHORT_REPEAT = 1u << 3,
    R1_CANDIDATE_LEXICAL_REPEAT = 1u << 8,
    R1_CANDIDATE_CONFIRMED_SHORT_GREETING = 1u << 9,
    R1_CANDIDATE_SHORT_GREETING_FOLLOWUP = 1u << 10,
    R1_CANDIDATE_LEXICAL_TAIL_SUPPORTED = 1u << 11
};
typedef int (*r1_candidate_quiet_fn)(void *user, const r1_candidate_event *left, const r1_candidate_event *right);
enum r1_candidate_result r1_candidate_merge_offer_with_quiet(r1_candidate_merge *merge,
    const r1_candidate_event *event, uint64_t available_sample, enum r1_candidate_policy policy,
    r1_candidate_quiet_fn quiet, void *user);
#ifdef R1_ADLA_RESEARCH_K1_CONFIRMED_OWNER_TICK
enum r1_candidate_result r1_candidate_merge_offer_with_review_clock(r1_candidate_merge *merge,
    const r1_candidate_event *event, uint64_t available_sample, enum r1_candidate_policy policy,
    r1_candidate_quiet_fn quiet, void *user, uint64_t review_ready_sample);
#endif
#endif

void r1_candidate_merge_reset(r1_candidate_merge *merge, uint64_t segment, uint64_t origin);

/* Both inputs arrive on one sample clock, ordered by delivery, source and
 * acoustic end. The secondary must already have passed its review. Delivery
 * cannot exceed the available PCM or be deferred by this arbiter. */
enum r1_candidate_result r1_candidate_merge_offer(r1_candidate_merge *merge,
    const r1_candidate_event *event, uint64_t available_sample);
enum r1_candidate_result r1_candidate_merge_offer_with_policy(r1_candidate_merge *merge,
    const r1_candidate_event *event, uint64_t available_sample, enum r1_candidate_policy policy);

#ifdef __cplusplus
}
#endif
#endif

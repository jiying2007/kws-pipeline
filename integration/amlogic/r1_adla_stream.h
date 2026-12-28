#ifndef R1_ADLA_STREAM_H
#define R1_ADLA_STREAM_H

#include "fsmn_sdk.h"
#ifdef R1_ADLA_RESEARCH_CANDIDATE_MERGE
#include "r1_candidate_merge.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct r1_adla_stream r1_adla_stream;
typedef struct r1_adla_model r1_adla_model;

typedef struct {
    uint64_t frames;
    uint64_t events;
    uint64_t consumed_bytes;
    size_t model_bytes;
    size_t state_bytes;
} r1_adla_stats;

typedef struct {
    uint64_t segment;
    uint64_t origin;
    uint64_t next_sample;
} r1_adla_pcm_clock;

/* The snapshot is authenticated once and stays alive while referenced by a
 * stream. Callers hold their model reference through create_from_model. */
r1_adla_model *r1_adla_model_load(const char *model_path);
void r1_adla_model_release(r1_adla_model *model);

/* Each stream owns its NPU context and audio timeline. Calls on the same
 * stream must be serialized. Callbacks must not re-enter that stream.
 * The table bytes are copied. The optional profile path lives until destroy. */
r1_adla_stream *r1_adla_create(const char *model_path, const unsigned char *tables,
    size_t table_bytes, uint64_t origin, fsmn_event_fn event_fn, fsmn_frame_fn frame_fn,
    void *user, const char *profile_path);
r1_adla_stream *r1_adla_create_from_model(r1_adla_model *model, const unsigned char *tables,
    size_t table_bytes, uint64_t origin, fsmn_event_fn event_fn, fsmn_frame_fn frame_fn,
    void *user, const char *profile_path);
int r1_adla_feed(r1_adla_stream *stream, const unsigned char *pcm, size_t bytes, size_t *consumed);
int r1_adla_finish(r1_adla_stream *stream);
int r1_adla_reset(r1_adla_stream *stream, uint64_t origin);
int r1_adla_notify_gap(r1_adla_stream *stream, uint64_t origin);
int r1_adla_destroy(r1_adla_stream *stream);
int r1_adla_get_stats(const r1_adla_stream *stream, r1_adla_stats *stats);
/* Snapshot the committed PCM timeline from its serialized owner. A partial
 * PCM16 sample does not advance next_sample. */
int r1_adla_get_pcm_clock(const r1_adla_stream *stream, r1_adla_pcm_clock *clock);
int r1_adla_get_last_profile(r1_adla_stream *stream, uint64_t *hardware_us, uint64_t *software_us);

#ifdef R1_ADLA_RESEARCH_CANDIDATE_MERGE
typedef int (*r1_adla_candidate_fn)(void *user, const r1_candidate_event *candidate);

/* Start a combined callback on a fresh stream created without an event_fn.
 * Submit already-reviewed secondary events immediately after the matching
 * PCM feed, in acoustic-end order when several share that block. */
int r1_adla_enable_candidate_merge(r1_adla_stream *stream, r1_adla_candidate_fn callback, void *user);
int r1_adla_publish_secondary(r1_adla_stream *stream, const r1_candidate_event *candidate);
enum { R1_ADLA_SECONDARY_STALE = 1 };
/* The capture owner calls this after its native feed. On input,
 * candidate->delivery_sample is the reviewed PCM's readiness sample.
 * The merger receives the current committed delivery clock instead.
 * Results from old segments or past max_wait_samples are discarded. */
int r1_adla_publish_reviewed(r1_adla_stream *stream, const r1_candidate_event *candidate,
                             uint64_t max_wait_samples);
/* Opt into the separated-first-word cooldown study after enabling merge and
 * before feeding PCM. Reset clears event history and retains the policy. */
int r1_adla_enable_separated_first_word(r1_adla_stream *stream);
/* Also allow a separately reviewed second word after a native one. The gap
 * must exceed 280 ms, with at least 600 ms duration and at most 300 ms age.
 * Enable at the same point in the stream lifecycle as the first-word policy. */
int r1_adla_enable_separated_words(r1_adla_stream *stream);
#endif

#ifdef R1_ADLA_RESEARCH_TERMINAL_PCM
/* Enable outside capture callbacks. Offers never wait for a score. The caller
 * supplies a first-word candidate's exact future event identity and an already
 * accepted PCM crop ending at observed_end. Acoustic_end is crop-relative.
 * Delivery timing comes from the existing event, not the offered key. */
int r1_adla_enable_terminal_pcm(r1_adla_stream *stream);
int r1_adla_offer_terminal_pcm(r1_adla_stream *stream, const fsmn_event *key,
    uint64_t observed_end, const int16_t *pcm, size_t samples, size_t acoustic_end);
#ifdef R1_ADLA_RESEARCH_K1_FORWARD
typedef struct {
    uint64_t proposed, submitted, confirmed, ready, vetoed;
    uint64_t job_segment, job_frame, submitted_ns, started_ns, finished_ns;
    uint64_t confirm_segment, confirm_frame, confirm_ns;
    uint64_t cache_frames, cache_prepare_ns, cache_prepare_max_ns;
} r1_adla_terminal_pcm_stats;

/* Select native forward-candidate mode before feeding a new stream. */
int r1_adla_enable_forward_terminal_pcm(r1_adla_stream *stream);
int r1_adla_enable_forward_terminal_cache(r1_adla_stream *stream);
int r1_adla_get_forward_terminal_pcm_stats(const r1_adla_stream *stream,
    r1_adla_terminal_pcm_stats *stats);
#endif
#endif

#ifdef __cplusplus
}
#endif
#endif

#include "r1_sherpa_delivery.h"

int r1_sherpa_deliver_pending(r1_sherpa_worker *worker, r1_adla_stream *stream,
    uint64_t max_wait_samples, r1_sherpa_delivery_stats *stats)
{
    if (!worker || !stream || !stats)
        return FSMN_BAD_ARGUMENT;

    r1_sherpa_pcm_event events[R1_SHERPA_WORKER_SLOTS];
    size_t count = r1_sherpa_worker_take(worker, events);
    for (size_t i = 1; i < count; ++i) {
        r1_sherpa_pcm_event next = events[i];
        size_t position = i;
        while (position && next.end_sample < events[position - 1].end_sample) {
            events[position] = events[position - 1];
            --position;
        }
        events[position] = next;
    }
    for (size_t i = 0; i < count; ++i) {
        const r1_sherpa_pcm_event *event = &events[i];
        r1_candidate_event candidate = {.segment = event->segment, .start_sample = event->start_sample,
            .end_sample = event->end_sample, .delivery_sample = event->ready_sample,
            .word = event->word, .source = R1_CANDIDATE_SECONDARY};
#ifdef R1_ADLA_RESEARCH_REPEAT_REVIEW
        candidate.evidence = r1_sherpa_candidate_evidence(event);
#endif
        ++stats->reviewed;
        stats->callback_ready_sample = event->ready_sample;
        int rc = r1_adla_publish_reviewed(stream, &candidate, max_wait_samples);
        stats->callback_ready_sample = 0;
        if (rc == R1_ADLA_SECONDARY_STALE) {
            ++stats->stale;
        } else if (rc != FSMN_OK) {
            return rc;
        }
    }
    return FSMN_OK;
}

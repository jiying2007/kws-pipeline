#include "r1_sherpa_delivery.h"
#include <stdio.h>
#include <string.h>
extern int r1_v460_veto_short_greeting(const r1_adla_stream *,uint64_t,uint64_t,uint64_t,uint64_t);
extern void r1_v461_record_veto(r1_adla_stream *,uint64_t,uint64_t,uint64_t,uint64_t);
extern int r1_v461_crosses_veto(const r1_adla_stream *,uint64_t,uint64_t,uint64_t,uint64_t);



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
        if (event->word==1 && !strcmp(event->tag,"c1") &&
            r1_v460_veto_short_greeting(stream,event->segment,event->start_sample,event->end_sample,event->ready_sample)) {
            r1_v461_record_veto(stream,event->segment,event->start_sample,event->end_sample,event->ready_sample);
            fprintf(stderr,"v460-c1-veto %llu %llu %llu\n",(unsigned long long)event->start_sample,
                    (unsigned long long)event->end_sample,(unsigned long long)event->ready_sample);
            continue;
        }
        if (event->word==2 && candidate.evidence==0 && !strcmp(event->tag,"k2") &&
            r1_v461_crosses_veto(stream,event->segment,event->start_sample,event->end_sample,event->ready_sample)) {
            fprintf(stderr,"v461-k2-overlap %llu %llu %llu\n",(unsigned long long)event->start_sample,
                    (unsigned long long)event->end_sample,(unsigned long long)event->ready_sample);
            continue;
        }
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

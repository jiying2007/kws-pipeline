#include "kws-v456-capture-head.h"
#include "kws-v452-live.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include "kws-v477-ctc.inc"

int r1_v455_latest_projection(const r1_adla_stream *, float *, uint64_t *);
int v455_projection(struct v452_stream *, const float *, uint64_t, uint64_t);

enum { HEAD_PACKET_BYTES = 640, FIXED_FOLD = 1 };

struct r1_v456_head {
    struct v452_stream *detector;
    uint64_t segment, origin, next;
    int started, suspended, trace_enabled, shadow;
    v477_state *compact;
};

r1_v456_head *r1_v456_head_create(int trace_enabled)
{
    r1_v456_head *head = calloc(1, sizeof(*head));
    if (head) {
        head->trace_enabled = trace_enabled;
        const char *path = getenv("KWS_V477_CTC");
        head->shadow = getenv("KWS_V477_SHADOW") != NULL;
        if (path) {
            head->compact = v477_open(path);
            if (!head->compact)
                fprintf(stderr, "v477-disabled init\n");
        }
    }
    return head;
}

void r1_v456_head_destroy(r1_v456_head *head)
{
    if (!head)
        return;
    v452_close(head->detector);
    v477_close(head->compact);
    free(head);
}

static void restart(r1_v456_head *head, const r1_adla_capture_span *span)
{
    v452_close(head->detector);
    head->detector = NULL;
    head->segment = span->segment;
    head->origin = span->segment_origin;
    head->next = span->first_sample;
    head->started = 1;
    head->suspended = span->first_sample != head->origin;
    if (!head->suspended) {
        head->detector = v452_open(NULL, FIXED_FOLD, 0.f);
        head->suspended = !head->detector;
    }
    if (head->compact)
        v477_reset(head->compact);
    if (head->trace_enabled)
        fprintf(stderr, "v456-epoch %" PRIu64 " %" PRIu64 " %d\n",
                head->segment, head->origin, head->suspended);
}

int r1_v466_review_hint(r1_v456_head *head, r1_adla_stream *native, const r1_adla_capture_span *span,
                       const unsigned char *pcm, size_t bytes,
                       v477_publish_fn publish, void *user)
{
    if (!head || !native || !span || !pcm)
        return FSMN_BAD_ARGUMENT;
    if (!head->started || head->segment != span->segment)
        restart(head, span);
    if (head->suspended)
        return FSMN_OK;
    if (bytes != HEAD_PACKET_BYTES || span->segment_origin != head->origin ||
        span->first_sample != head->next || span->end_sample < span->first_sample ||
        span->end_sample - span->first_sample != HEAD_PACKET_BYTES / 2) {
        head->suspended = 1;
        return FSMN_OK;
    }

    uint64_t dependency = 0;
    float projection[256];
    const int ready = r1_v455_latest_projection(native, projection, &dependency);
    const uint64_t relative = span->end_sample - head->origin;
    struct v452_event event;
    if (ready < 0 || (ready && (dependency < head->origin ||
        v455_projection(head->detector, projection, dependency - head->origin, relative) != 0))) {
        head->suspended = 1;
        return FSMN_OK;
    }
    const int result = v452_feed(head->detector, pcm, bytes, relative, &event);
    head->next = span->end_sample;
    if (result < 0) {
        head->suspended = 1;
        return FSMN_OK;
    }
    if (head->compact && !v477_observe(head->compact, span, pcm)) {
        fprintf(stderr, "v477-disabled runtime\n");
        v477_close(head->compact);
        head->compact = NULL;
    }
    if (head->compact) {
        if (result)
            head->compact->projection = (v477_span){head->origin + event.first,
                head->origin + event.last, head->origin + event.ready};
        v477_join(head->compact, native, span, head->shadow, publish, user);
    }
    if (!result)
        return FSMN_OK;
    if (head->trace_enabled)
        fprintf(stderr, "v466-review-hint %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                span->segment, head->origin + event.first, head->origin + event.last, head->origin + event.ready);
    return 1;
}

#ifndef KWS_V456_CAPTURE_HEAD_H
#define KWS_V456_CAPTURE_HEAD_H

#include "r1_adla_capture.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct r1_v456_head r1_v456_head;
r1_v456_head *r1_v456_head_create(int trace_enabled);
void r1_v456_head_destroy(r1_v456_head *);
typedef int (*v477_publish_fn)(void *, r1_adla_stream *, const r1_candidate_event *, uint64_t);
int r1_v466_review_hint(r1_v456_head *, r1_adla_stream *, const r1_adla_capture_span *,
                       const unsigned char *pcm, size_t bytes, v477_publish_fn publish, void *user);

#ifdef __cplusplus
}
#endif
#endif

#ifndef KWS_CTC_RECENT_PREPARED_H
#define KWS_CTC_RECENT_PREPARED_H
#include <stddef.h>
#include <stdint.h>
#define KWS_RECENT_MAX_QUERY 32
#define KWS_RECENT_MAX_RAW 256
#define KWS_RECENT_MAX_CLASSES (KWS_RECENT_MAX_QUERY + 3)
typedef struct {
    double d[2][KWS_RECENT_MAX_QUERY][KWS_RECENT_MAX_CLASSES];
    uint16_t raw_map[KWS_RECENT_MAX_RAW];
    uint8_t dest[KWS_RECENT_MAX_QUERY][KWS_RECENT_MAX_CLASSES];
    uint8_t hit[KWS_RECENT_MAX_QUERY][KWS_RECENT_MAX_CLASSES];
} kws_recent_scratch;
/* Returns 0 on success, -1 invalid input/mass. Caller owns scratch.
   Prepared row-major weights plus row normalizer, blank raw label 0. No heap allocation.
   Recent zone is the last last_frames of this available posterior array. */
int kws_recent_completion_prepared(const double *prepared, size_t frames, size_t classes,
                          const uint16_t *query, size_t query_len,
                          size_t last_frames, uint16_t epsilon, kws_recent_scratch *scratch,
                          double *mass);
size_t kws_recent_prepared_scratch_bytes(void);
/* Caller provides frames*(classes+1) doubles. Epsilon=0 means ordinary raw CTC. */
int kws_recent_prepare(const float *logp,size_t frames,size_t classes,double *out);
#endif

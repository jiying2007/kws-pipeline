#ifndef KWS_ADAPTIVE_ENDPOINT_H
#define KWS_ADAPTIVE_ENDPOINT_H
#include <stdint.h>
typedef struct {
 double ring[100], sorted[100];
 uint32_t n, next, high_run, low_run, hang;
 uint64_t clock, onset, start;
 int active;
} kws_adaptive_endpoint;
typedef struct { uint64_t start,cut,last; int reason; } kws_endpoint_segment;
int kws_adaptive_init(kws_adaptive_endpoint *s, uint32_t hang);
/* One 320 sample block of finite dBFS. 1 emitted, 0 no segment, -1 invalid. */
int kws_adaptive_step(kws_adaptive_endpoint *s,double dbfs,kws_endpoint_segment *result);
#endif

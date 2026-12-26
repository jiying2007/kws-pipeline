#ifndef KWS_ORDERED_SEGMENT_EMIT_C11_H
#define KWS_ORDERED_SEGMENT_EMIT_C11_H
#include <stddef.h>
typedef struct { size_t tick, eligible_start; } kws_ordered_emit;
void kws_ordered_emit_reset(kws_ordered_emit *s);
int kws_ordered_emit_tick(kws_ordered_emit *s,const float *a,const float *b,size_t w,float bias,size_t *start,size_t *end,size_t *role,float *score);
#endif

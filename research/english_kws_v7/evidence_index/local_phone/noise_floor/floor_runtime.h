#ifndef KWS_FLOOR_RUNTIME_H
#define KWS_FLOOR_RUNTIME_H
#include <stddef.h>
#define KWS_FLOOR_BANDS 40
typedef struct { float floor[KWS_FLOOR_BANDS]; int initialized; } kws_floor_state;
void kws_floor_reset(kws_floor_state *st);
void kws_floor_process(kws_floor_state *st,const float *x,float *out,size_t frames);
#endif

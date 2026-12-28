#ifndef KWS_STACK20_H
#define KWS_STACK20_H
#include <stddef.h>
typedef struct {float prev[80],cur[80];unsigned used;} kws_stack20_state;
void kws_stack20_init(kws_stack20_state *s);
/* Input one 80-bin 10ms frame. Returns 1 on every second frame, 0 pending, -1 invalid. */
int kws_stack20_push(kws_stack20_state *s,const float mel[80],float out[160]);
#endif

#ifndef EVENT_PULSE_C11_H
#define EVENT_PULSE_C11_H
#include <stddef.h>
typedef struct { int armed, previous_emission, previous_boundary; } kws_event_rearm;
void kws_event_rearm_reset(kws_event_rearm *s);
int kws_event_rearm_tick(kws_event_rearm *s,double emission,double boundary);
int kws_event_compete(double role,double rival,double *out);
int kws_event_head_tick(const double *x,size_t n,const double *mu,const double *sd,const double *w1,const double *b1,size_t nh,const double *w2,const double *b2,double *scratch,double *out);
#endif

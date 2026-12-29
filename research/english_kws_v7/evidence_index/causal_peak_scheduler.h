#ifndef KWS_CAUSAL_PEAK_SCHEDULER_H
#define KWS_CAUSAL_PEAK_SCHEDULER_H
#include <stddef.h>
#include <stdint.h>
/* Caller owns state arrays; no allocations or hidden clock. */
typedef enum { KWS_PEAK_RISE=0, KWS_PEAK_CONFIRM=1, KWS_PEAK_RETRY=2 } kws_peak_mode;
typedef struct { double previous,peak; uint64_t start; int pending; } kws_peak_query;
typedef struct { kws_peak_query *q; size_t n; double floor,drop; uint64_t tick,wait; kws_peak_mode mode; } kws_peak;
int kws_peak_init(kws_peak*,kws_peak_query*,size_t,double,double,uint64_t,kws_peak_mode);
void kws_peak_reset(kws_peak*);
int kws_peak_step(kws_peak*,double ratio,const double *scores,uint8_t *eligible);
int kws_peak_commit(kws_peak*,int accepted,const uint8_t *eligible);
typedef struct { uint64_t rate,unit,capacity,credit,clock,calls; } kws_peak_budget;
int kws_peak_budget_init(kws_peak_budget*,uint64_t rate_num,uint64_t rate_den,uint64_t burst,uint64_t sample_rate);
int kws_peak_budget_tick(kws_peak_budget*,uint64_t stamp,int want,int *call);
#endif

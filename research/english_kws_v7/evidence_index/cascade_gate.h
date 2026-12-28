#ifndef KWS_CASCADE_GATE_H
#define KWS_CASCADE_GATE_H
#include <stdint.h>
#include <stddef.h>
#define KWS_CASCADE_MAX_QUERY 64
typedef struct {
    uint64_t rate,unit,capacity,credit,clock,flow,calls;
    double floor,ratio,epsilon,previous[KWS_CASCADE_MAX_QUERY];
    size_t queries;
    unsigned has_flow;
} kws_cascade_gate;
size_t kws_cascade_gate_bytes(void);
int kws_cascade_init(kws_cascade_gate *s,uint64_t rate_num,uint64_t rate_den,
                     uint64_t burst,uint64_t sample_rate,double floor,double ratio,double epsilon);
int kws_cascade_step(kws_cascade_gate *s,uint64_t stamp,uint64_t flow,const double *scores,
                     size_t n,uint64_t *rise_mask,int *call);
#endif

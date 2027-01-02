#ifndef KWS_BOTTLENECK_RUNTIME_H
#define KWS_BOTTLENECK_RUNTIME_H
#include <stdint.h>
#define BN_PHONES 39
#define BN_MAX_QUERY 8
#define BN_MAX_BANK 16
#define BN_MAX_D 18
#define BN_MIN_D 2
#define BN_RING (BN_MAX_D+1)
typedef struct {
    uint64_t frames;
    unsigned count;
    unsigned len[BN_MAX_BANK];
    unsigned query[BN_MAX_BANK][BN_MAX_QUERY];
    double prefix[BN_RING][BN_PHONES];
    double dp[BN_MAX_BANK][BN_MAX_QUERY][BN_RING];
} bn_state;
int bn_init(bn_state *s,unsigned count,const unsigned *lengths,const unsigned *query);
int bn_step(bn_state *s,const double *e,double *score);
unsigned bn_state_bytes(void);
int bn_run(bn_state *s,const double *e,unsigned frames,double *out);
#endif

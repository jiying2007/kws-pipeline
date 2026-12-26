#ifndef KWS_WINDOW_VERIFIER_C11_H
#define KWS_WINDOW_VERIFIER_C11_H
#include <stddef.h>
#include <stdint.h>
/* Same-window causal query local score matrix [ticks,states], two boundary
 * states. Caller owns dp[states], sum[states], count[states], back[ticks*states]. */
int kws_wv_features(const float *local,size_t ticks,size_t states,
                   float query,float ctc,float *features,
                   float *dp,float *sum,size_t *count,uint8_t *back,size_t back_cap);
/* cols index eight features; normalization and matrices caller-owned,
 * hidden=0 linear; otherwise hidden<=16, input-major tanh layer. */
int kws_wv_logit(const float *features,const unsigned *cols,size_t n,
                 const float *mu,const float *sd,const float *hidden_w,
                 const float *hidden_b,size_t hidden,const float *out_w,
                 float out_b,float *logit);
#endif

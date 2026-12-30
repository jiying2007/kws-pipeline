#ifndef KWS_TINY_GRU_H
#define KWS_TINY_GRU_H
#include <stddef.h>
/* PyTorch r,z,n GRU column-vector weights, external feature normalization.
 * Caller owns zero-initialized state; no allocation or lookahead. */
#define KWS_GRU_INPUT 128
#define KWS_GRU_HIDDEN 32
#define KWS_GRU_MAX_OUTPUT 32
int kws_gru_run(const float *wi,const float *wh,const float *bi,const float *bh,const float *wo,const float *bo,
 const float *input,size_t frames,size_t outputs,int direction,float *state,float *result);
#endif

#ifndef KWS_CAUSAL_FEATURE_ADAPTER_H
#define KWS_CAUSAL_FEATURE_ADAPTER_H
#include <stddef.h>
#include <stdint.h>
#define KWS_ADAPTER_IN 416
#define KWS_ADAPTER_STAGE 256
#define KWS_ADAPTER_WIDTH 32
typedef struct {float history[2][KWS_ADAPTER_WIDTH];} kws_adapter_state;
typedef struct {
 const float *down_weight,*down_bias,*temporal_weight,*temporal_bias,*up_weight,*up_bias;
} kws_adapter_weights;
void kws_adapter_reset(kws_adapter_state *s);
/* One 20ms feature row; row data and weights must be finite. No allocation.
   Input/output may be identical; raw channels 256..415 are passed through. */
int kws_adapter_step(kws_adapter_state *s,const kws_adapter_weights *w,const float *in,float *out);
#endif

#ifndef KWS_CAUSAL_CONV_GRU_H
#define KWS_CAUSAL_CONV_GRU_H
/* Frozen research encoder geometry: 160 stacked log-mel bins, 48 hidden,
 * causal kernel=3 and PyTorch GRU reset/update/new ordering. Input is
 * already normalized. Weights are caller-owned float32 row-major. */
#define KWS_CG_D 160
#define KWS_CG_H 48
typedef struct {const float *conv,*conv_bias,*ih,*hh,*bi,*bh;} kws_cg_weights;
typedef struct {float history[2][KWS_CG_D],hidden[KWS_CG_H];} kws_cg_state;
void kws_cg_reset(kws_cg_state *s);
int kws_cg_tick(kws_cg_state *s,const kws_cg_weights *w,const float *x,float *out);
#endif

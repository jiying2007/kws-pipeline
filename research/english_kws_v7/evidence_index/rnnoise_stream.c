/* 16kHz physical block → causal polyphase FIR → official RNNoise → causal FIR.
 * Returned block is on the delayed clock. Caller must respect 340-sample
 * nominal alignment and never emit a cut before its completed 160-sample block. */
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include "rnnoise.h"
#include "fir_coefficients.h"
typedef struct {
    DenoiseState *rn;
    double up[21], down[61];
    unsigned up_pos, down_pos;
    int mode;
    uint64_t samples;
} KwsRn;
size_t kws_rn_state_bytes(void){return sizeof(KwsRn)+(size_t)rnnoise_get_size();}
void *kws_rn_create(void){
    KwsRn *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    if(rnnoise_get_frame_size()!=480 || !(s->rn=rnnoise_create(NULL))){free(s);return NULL;}
    return s;
}
void kws_rn_destroy(void *ptr){KwsRn *s=ptr;if(s){rnnoise_destroy(s->rn);free(s);}}
int kws_rn_process(void *ptr, const double *in, double *out, int neural){
    if(!ptr||!in||!out||(neural!=0&&neural!=1))return -1;
    for(unsigned i=0;i<160;i++)if(!isfinite(in[i]))return -2;
    KwsRn *s=ptr; if(s->samples && s->mode!=neural)return -4;
    s->mode=neural; float u[480],y[480];
    for(unsigned i=0;i<160;i++){
        s->up[s->up_pos]=in[i];
        for(unsigned phase=0;phase<3;phase++){
            double z=0;
            for(unsigned k=phase;k<61;k+=3){
                unsigned lag=k/3,index=(s->up_pos+21-lag)%21;
                z+=s->up[index]*(3.0*coeff[k]);
            }
            u[3*i+phase]=(float)z;
        }
        s->up_pos=(s->up_pos+1)%21;
    }
    if(neural){float v=rnnoise_process_frame(s->rn,y,u);if(!isfinite(v))return -3;}
    for(unsigned i=0;i<480;i++){
        const float a=neural?y[i]:u[i];if(!isfinite(a))return -3;
        s->down[s->down_pos]=(double)a;
        if(i%3==0){
            double z=0;
            for(unsigned k=0;k<61;k++)z+=s->down[(s->down_pos+61-k)%61]*coeff[k];
            out[i/3]=z;
        }
        s->down_pos=(s->down_pos+1)%61;
    }
    s->samples+=160;
    return 0;
}

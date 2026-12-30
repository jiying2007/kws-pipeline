#include "episode_rearm.h"
#include <math.h>
#include <string.h>
size_t kws_arm_bytes(void){return sizeof(kws_arm_state);}
int kws_arm_init(kws_arm_state *s,size_t n,unsigned required,uint64_t period,int group){
    if(!s||!n||n>KWS_ARM_MAX||!required||required>255||!period||(group!=0&&group!=1))return -1;
    memset(s,0,sizeof(*s));s->n=(uint8_t)n;s->required=(uint8_t)required;s->period=period;s->global=(uint8_t)group;
    memset(s->armed,1,n);return 0;
}
int kws_arm_step(kws_arm_state *s,uint64_t clock,const double *x,uint8_t *why,int *winner){
    if(!s||!x||!why||!winner||!s->n||s->n>KWS_ARM_MAX||!s->period||!s->required)return -1;
    if(s->started && (clock<=s->last||clock-s->last!=s->period))return -1;
    for(size_t i=0;i<s->n;i++)if(!isfinite(x[i]))return -1;
    s->last=clock;s->started=1;
    int best=-1,any=0;
    for(size_t i=0;i<s->n;i++){
        why[i]=KWS_ARM_LOW;
        if(x[i]>=0){any=1;why[i]=KWS_ARM_HELD;
            if(s->armed[i]){why[i]=KWS_ARM_LOSER;if(best<0||x[i]>x[best])best=(int)i;}
        }
    }
    if(s->global){
        /* One union episode; staggered high lanes suppressed until
           all lanes low for N actual releases. */
        if(any){for(size_t i=0;i<s->n;i++){s->armed[i]=0;s->lows[i]=0;}}
        else{if(s->lows[0]<s->required)s->lows[0]++;if(s->lows[0]>=s->required)memset(s->armed,1,s->n);}
    }else for(size_t i=0;i<s->n;i++){
        if(x[i]>=0){s->lows[i]=0;s->armed[i]=0;}
        else{if(s->lows[i]<s->required)s->lows[i]++;if(s->lows[i]>=s->required)s->armed[i]=1;}
    }
    if(best>=0)why[best]=KWS_ARM_WIN;
    *winner=best;return 0;
}

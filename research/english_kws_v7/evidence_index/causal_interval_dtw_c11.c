#include "causal_interval_dtw_c11.h"
#include <math.h>
#include <stdint.h>
size_t kws_dtw_cells(size_t w,size_t l) {
    if (!w || !l || w>UINT16_MAX || l>UINT16_MAX || w>UINT16_MAX-l+1u || w>SIZE_MAX/l) return 0;
    return w*l;
}
int kws_dtw_reset(kws_dtw_state *s) {
    if (!s || !s->acc || !s->steps || !kws_dtw_cells(s->max_ticks,s->template_len)) return -1;
    s->live=0;return 0;
}
int kws_dtw_init(kws_dtw_state *s,double *acc,uint16_t *steps,size_t capacity,size_t w,size_t l) {
    size_t n=kws_dtw_cells(w,l);
    if (!s || !acc || !steps || !n || capacity<n) return -1;
    s->acc=acc;s->steps=steps;s->max_ticks=w;s->template_len=l;s->live=0;return 0;
}
int kws_dtw_push(kws_dtw_state *s,const float *cost,size_t n,float *out,size_t out_n) {
    if (!s || !s->acc || !s->steps || !cost || !out || n!=s->template_len || out_n<s->max_ticks ||
        !kws_dtw_cells(s->max_ticks,n) || s->live>s->max_ticks) return -1;
    for(size_t j=0;j<n;j++)if(!isfinite(cost[j]) || cost[j]<0.f || cost[j]>2.f)return -1;
    size_t live=s->live<s->max_ticks?s->live+1:s->live;
    /* Descending age: previous age-1 is untouched. Within age, ascending template position. */
    for(size_t a=live;a-- > 1;) {
        size_t i=a*n,p=(a-1)*n;
        s->acc[i]=s->acc[p]+cost[0];s->steps[i]=(uint16_t)(s->steps[p]+1u);
        for(size_t j=1;j<n;j++) {
            double v=s->acc[p+j-1];uint16_t k=s->steps[p+j-1];
            if(s->acc[p+j]<v){v=s->acc[p+j];k=s->steps[p+j];}
            if(s->acc[i+j-1]<v){v=s->acc[i+j-1];k=s->steps[i+j-1];}
            s->acc[i+j]=v+cost[j];s->steps[i+j]=(uint16_t)(k+1u);
        }
        out[a]=(float)(s->acc[i+n-1]/s->steps[i+n-1]);
    }
    s->acc[0]=cost[0];s->steps[0]=1;
    for(size_t j=1;j<n;j++){s->acc[j]=s->acc[j-1]+cost[j];s->steps[j]=(uint16_t)(j+1u);}
    out[0]=(float)(s->acc[n-1]/s->steps[n-1]);
    for(size_t a=live;a<s->max_ticks;a++)out[a]=INFINITY;
    s->live=live;return 0;
}

#include "event_presence_ring.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
int main(void){
    kws_presence_ring s,before;float h[48]={0},w[48]={0},out[35];w[0]=2.f;
    kws_presence_reset(&s);
    for(size_t i=0;i<100;i++){
        h[0]=(float)i;
        size_t live=kws_presence_push(&s,h,w,0.5f,out);
        if(live!=(i+1<35?i+1:35))return 1;
        for(size_t age=0;age<live;age++){
            float expected=2.f*(float)i-(float)age+0.5f;
            if(fabsf(out[age]-expected)>1e-6f)return 2;
        }
    }
    before=s;h[0]=NAN;
    if(kws_presence_push(&s,h,w,0.5f,out)!=0||memcmp(&s,&before,sizeof s)!=0)return 3;
    h[0]=0;w[0]=INFINITY;
    if(kws_presence_push(&s,h,w,0.5f,out)!=0||memcmp(&s,&before,sizeof s)!=0)return 4;
    kws_presence_reset(&s);w[0]=2.f;h[0]=4.f;
    if(kws_presence_push(&s,h,w,0.5f,out)!=1||fabsf(out[0]-8.5f)>1e-6f)return 5;
    puts("presence ring: wrap, reset, invalid input, causal age means PASS");return 0;
}

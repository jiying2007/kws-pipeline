#include "causal_local_vowel_c11.h"
#include <math.h>
#include <string.h>
void kws_local_vowel_reset(kws_local_vowel_state *s){if(s){memset(s,0,sizeof(*s));s->armed[0]=s->armed[1]=1;s->off[0]=s->off[1]=3;}}
static int frame(kws_local_vowel_state *s,const kws_pcm40_tables *t,const kws_local_vowel_model *m,kws_local_vowel_emit emit,void *ctx)
{
    float a[40],x[20],z[100],score[3];double sum=0,energy=0,best=-1e300;
    if(kws_pcm40_frame(t,s->pcm,a))return -1;
    for(int i=0;i<20;i++){x[i]=(float)(.5*((double)a[2*i]+a[2*i+1]));sum+=x[i];}
    for(int i=0;i<20;i++)x[i]-=(float)(sum/20);
    for(int i=0;i<400;i++){double v=s->pcm[i];energy+=v*v;}
    for(int lag=40;lag<=160;lag++){double v=0;for(int i=lag;i<400;i++)v+=(double)s->pcm[i]*s->pcm[i-lag];if(v>best)best=v;}
    int g=energy>0&&sqrt(energy/400)/32768>=.006&&best/energy>=.35;
    int slot=(int)s->slot;s->gate[slot]=g;
    for(int i=0;i<20;i++)s->frames[slot][i]=(m->adapt&&s->valid)?x[i]-s->mean[i]:x[i];
    if(m->adapt){if(g){if(!s->valid){memcpy(s->mean,x,sizeof(x));s->valid=1;}else for(int i=0;i<20;i++)s->mean[i]=.98f*s->mean[i]+.02f*x[i];s->quiet=0;}else {if(s->quiet<50)s->quiet++;if(s->quiet>=50){s->valid=0;memset(s->mean,0,sizeof(s->mean));}}}
    s->slot=(s->slot+1)%5;if(s->frames_seen<5)s->frames_seen++;if(s->frames_seen<5)return 0;
    int gate=0;for(int j=0;j<5;j++)gate+=s->gate[j];gate=gate>=3;
    if(m->dim==100){for(int j=0;j<5;j++)memcpy(z+20*j,s->frames[(s->slot+j)%5],20*sizeof(float));}
    else {for(int j=0;j<20;j++){double v=0;for(int k=0;k<5;k++)v+=s->frames[k][j];z[j]=(float)(v/5);}}
    for(int c=0;c<3;c++){double v=m->w[m->dim][c];for(size_t j=0;j<m->dim;j++)v+=(double)(z[j]-m->mean[j])/m->scale[j]*m->w[j][c];score[c]=(float)v;}
    int a0=0,b0=-1;for(int c=1;c<3;c++){if(score[c]>=score[a0]){b0=a0;a0=c;}else if(b0<0||score[c]>=score[b0])b0=c;}
    int role=gate&&a0<2&&score[a0]>=.5f&&score[a0]-score[b0]>=.1f?a0:-1;int event=-1;
    for(int c=0;c<2;c++){
        if(role==c){s->off[c]=0;if(s->run[c]<3)s->run[c]++;if(s->armed[c]&&s->run[c]>=3){event=c;s->armed[c]=0;}}
        else{s->run[c]=0;if(s->off[c]<3)s->off[c]++;if(s->off[c]>=3)s->armed[c]=1;}
    }
    return emit(ctx,s->samples,score,gate,role,event)?-1:0;
}
int kws_local_vowel_push(kws_local_vowel_state *s,const kws_pcm40_tables *t,const kws_local_vowel_model *m,const int16_t *pcm,size_t n,kws_local_vowel_emit emit,void *ctx)
{
    if(!s||!t||!m||(!pcm&&n)||!emit||(m->dim!=20&&m->dim!=100)||s->failed||s->used>=400||s->slot>=5||s->frames_seen>5||n>UINT64_MAX-s->samples)return -1;
    if(m->adapt!=0&&m->adapt!=1)return -1;
    for(size_t j=0;j<m->dim;j++)if(!isfinite(m->scale[j])||m->scale[j]<=0||!isfinite(m->mean[j]))return -1;
    for(size_t j=0;j<=m->dim;j++)for(int c=0;c<3;c++)if(!isfinite(m->w[j][c]))return -1;
    for(size_t i=0;i<n;i++){s->pcm[s->used++]=pcm[i];s->samples++;if(s->used==400){int e=frame(s,t,m,emit,ctx);memmove(s->pcm,s->pcm+160,240*sizeof(int16_t));s->used=240;if(e){s->failed=1;return -1;}}}
    return 0;
}

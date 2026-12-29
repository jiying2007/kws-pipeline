#include "pcm40_c11.h"
#include <float.h>
#include <math.h>
#include <string.h>
#define PI 3.1415926535897932384626433832795
static double mel(double f){return 1127*log1p(f/700);}
void kws_pcm40_init_tables(kws_pcm40_tables *t)
{
    if(!t)return;
    memset(t,0,sizeof(*t));
    for(int i=0;i<400;i++)t->win[i]=pow(.5-.5*cos(2*PI*i/399),.85);
    for(int i=0;i<256;i++){t->re[i]=cos(-2*PI*i/512);t->im[i]=sin(-2*PI*i/512);}
    double low=mel(20),high=mel(8000),step=(high-low)/81;
    for(int k=0;k<257;k++){
        t->index[k][0]=t->index[k][1]=-1;
        double f=mel(k*16000.0/512);int n=0;
        for(int i=0;i<80;i++){
            double a=(f-(low+i*step))/step,b=((low+(i+2)*step)-f)/step;
            double w=fmin(a,b);
            if(w>0&&n<2){t->index[k][n]=(int16_t)i;t->weight[k][n++]=w;}
        }
    }
}
void kws_pcm40_reset(kws_pcm40_state *s){if(s)memset(s,0,sizeof(*s));}
static void frame(const kws_pcm40_tables *t,const int16_t *p,float *out)
{
    double re[512]={0},im[512]={0},power[80]={0};
    double mean=0;for(int i=0;i<400;i++)mean+=p[i];mean/=400;
    double prev=p[0]-mean;
    for(int i=0;i<400;i++){double x=p[i]-mean;re[i]=(x-.97*prev)*t->win[i];prev=x;}
    for(unsigned i=1,j=0;i<512;i++){
        unsigned bit=256;for(;j&bit;bit>>=1)j^=bit;j^=bit;
        if(i<j){double v=re[i];re[i]=re[j];re[j]=v;}
    }
    for(unsigned len=2;len<=512;len*=2){
        unsigned half=len/2,step=512/len;
        for(unsigned i=0;i<512;i+=len)for(unsigned j=0;j<half;j++){
            unsigned u=i+j,v=u+half,k=j*step;
            double a=re[v]*t->re[k]-im[v]*t->im[k],b=re[v]*t->im[k]+im[v]*t->re[k];
            re[v]=re[u]-a;im[v]=im[u]-b;re[u]+=a;im[u]+=b;
        }
    }
    for(int k=0;k<257;k++){
        double pwr=re[k]*re[k]+im[k]*im[k];
        for(int j=0;j<2;j++)if(t->index[k][j]>=0)power[t->index[k][j]]+=pwr*t->weight[k][j];
    }
    for(int j=0;j<40;j++){
        float a=(float)log(fmax(power[2*j],FLT_EPSILON)),b=(float)log(fmax(power[2*j+1],FLT_EPSILON));
        out[j]=.5f*(a+b);
    }
}
int kws_pcm40_frame(const kws_pcm40_tables *t,const int16_t *pcm,float *out40)
{
    if(!t||!pcm||!out40)return -1;
    frame(t,pcm,out40);return 0;
}
int kws_pcm40_push(kws_pcm40_state *s,const kws_pcm40_tables *t,const int16_t *pcm,size_t count,kws_pcm40_emit emit,void *ctx)
{
    if(!s||!t||(!pcm&&count)||!emit||s->used>=400||s->frames>=4||count>UINT64_MAX-s->samples)return -1;
    for(size_t i=0;i<count;i++){
        s->pcm[s->used++]=pcm[i];s->samples++;
        if(s->used==400){
            frame(t,s->pcm,s->stack+40*s->frames);
            memmove(s->pcm,s->pcm+160,240*sizeof(int16_t));s->used=240;
            if(++s->frames==4){s->frames=0;if(emit(ctx,s->stack,s->samples))return -1;}
        }
    }
    return 0;
}

#include "guard.h"
#include <string.h>
#include <math.h>
/* Power frames to an energy-normalized whole-word shape. */
void gate_feature(const float *z,int n,float *out) {
    double cm[20]={0},peak=0,global=0;
    for(int i=0;i<n*40;i++) if(z[i]>peak)peak=z[i];
    double floor=peak*1.e-6+1.e-14;
    for(int t=0;t<32;t++) {
        int pos=t*(n-1),i=pos/31,j=i+1<n?i+1:i;
        double f=(pos%31)/31.;
        for(int b=0;b<20;b++) {
            double v=0;
            for(int c=2*b;c<2*b+2;c++)
                v+=.5*((1.-f)*log(fmax(floor,z[40*i+c]))+f*log(fmax(floor,z[40*j+c])));
            out[20*t+b]=(float)v;
            cm[b]+=v/32.; global+=v/640.;
        }
    }
    for(int t=0;t<32;t++){
        double m=0,norm=0;
        for(int b=0;b<20;b++)m+=out[20*t+b]/20.;
        for(int b=0;b<20;b++){
            double x=out[20*t+b]-.75*cm[b]-.25*global-.75*(m-global);
            out[20*t+b]=(float)x;
            norm+=x*x;
        }
        for(int b=0;b<20;b++)out[20*t+b]/=(float)sqrt(norm+1.);
    }
}
/* Symmetric, diagonally banded DTW with transition cost. */
float gate_cost(const float *a,const float *b) {
    double prev[33]={0},next[33];
    for(int i=1;i<=32;i++)prev[i]=1.e9;
    for(int i=1;i<=32;i++){
        for(int j=0;j<=32;j++)next[j]=1.e9;
        for(int j=1;j<=32;j++){
            if(i-j>5 || j-i>5)continue;
            double d=0;
            for(int k=0;k<20;k++){
                double v=a[20*(i-1)+k]-b[20*(j-1)+k];d+=v*v;
            }
            next[j]=d+fmin(prev[j-1],.035+fmin(prev[j],next[j-1]));
        }
        memcpy(prev,next,sizeof prev);
    }
    return (float)(prev[32]/32.);
}
static void check(void *user,uint64_t time,const float s[24],unsigned mask){
    guard *g=user;
    ++g->candidates;
    if(g->pos>g->max_buffered_lag_samples)g->max_buffered_lag_samples=g->pos;
    if(mask){
        pair_state *p=&g->s;
        unsigned l=0,h=p->active_end,peak=0;
        for(unsigned i=0;i<h;i++)if(p->peak[i]>peak)peak=p->peak[i];
        double cut=fmax(96.,.035*peak);
        while(l<h && p->peak[l]<cut)l++;
        while(l<h && p->peak[h-1]<cut)h--;
        if(h-l<18)return;
        float q[640];
        gate_feature(p->power+40*l,(int)(h-l),q);
        const float *centers=g->model+PAIR_WEIGHT_FLOATS;
        for(int k=0;k<2;k++)if(mask&(1u<<k)){
            ++g->raw[k];
            const float *c=centers+k*1280;
            float best=fminf(gate_cost(q,c),gate_cost(q,c+640));
            if(!(best<=centers[2560+k])) mask&=~(1u<<k);
            else ++g->accepted[k];
        }
    }
    if(mask==3u)++g->conflicts;
    if(g->callback)g->callback(g->user,time,s,mask);
}
static double rms(const int16_t *x,unsigned count){
    double a=0;
    for(unsigned i=0;i<count;i++)a+=(double)x[i]*x[i];
    return sqrt(a/count);
}
/* Same RMS cap and relative dispersion limit as the original startup
 * estimator. Update from contiguous stable low-level runs only. */
static int learn(guard *g,const double *v,unsigned n){
    double mean=0,sq=0;
    if(n<18 || n>20)return 0;
    for(unsigned i=0;i<n;++i){
        mean+=v[i]/n;
        sq+=v[i]*v[i]/n;
    }
    if(mean<5 || mean>900 || sq>=1.0225*mean*mean)return 0;
    g->floor=mean;
    g->ready=1;
    ++g->floor_updates;
    return 1;
}
static void push(guard *g,const int16_t *x,double energy){
    static const int16_t zero[PAIR_HOP]={0};
    if(g->floor>0 && energy<=1.65*g->floor)x=zero;
    unsigned before=g->s.active_end;
    pair_feed(&g->s,x,PAIR_HOP,g->model,check,g);
    if(before<=PAIR_MAX && g->s.active_end>PAIR_MAX)++g->overlong;
}
/* Every held sample reaches pair_feed exactly once. During a callback pos
 * represents additional samples buffered beyond the current hop. */
static void release(guard *g,unsigned count){
    unsigned n=g->pos/PAIR_HOP;
    for(unsigned i=0;i<count;i++){
        g->pos-=PAIR_HOP;
        push(g,g->samples+i*PAIR_HOP,g->candidate[i]);
    }
    if(count<n){
        memmove(g->samples,g->samples+count*PAIR_HOP,g->pos*sizeof(int16_t));
        memmove(g->candidate,g->candidate+count,(n-count)*sizeof(double));
    }
}
static void complete(guard *g,unsigned valid,int final){
    unsigned n=g->pos/PAIR_HOP;
    double v=rms(g->samples+(n-1)*PAIR_HOP,valid);
    g->candidate[n-1]=v;
    /* Background already underneath the estimated floor: release without
     * lookahead. Adapt downward only on stable consecutive observations. */
    if(v<5 || (g->floor>0 && v<=1.65*g->floor)){
        release(g,n);
        g->quiet[g->quiet_n++]=v;
        if(g->quiet_n==20){
            if(learn(g,g->quiet,20))g->quiet_n=0;
            else {
                memmove(g->quiet,g->quiet+1,19*sizeof(double));
                g->quiet_n=19;
            }
        }
        return;
    }
    g->quiet_n=0;
    /* Loud activity is never used to raise the background estimate. */
    if(v>1200){
        release(g,n);
        return;
    }
    if(n==20 || final){
        if(learn(g,g->candidate,n) || final)release(g,n);
        else release(g,1);
    }
}
void guard_init(guard *g,const float *model,pair_emit emit,void *user){
    memset(g,0,sizeof *g);
    g->model=model;
    g->callback=emit;
    g->user=user;
    pair_init(&g->s);
}
void guard_feed(guard *g,const int16_t *x,size_t n){
    while(n){
        size_t take=PAIR_HOP-(g->pos%PAIR_HOP);
        if(take>n)take=n;
        memcpy(g->samples+g->pos,x,take*sizeof(int16_t));
        g->pos+=(unsigned)take;
        x+=take;
        n-=take;
        if(g->pos%PAIR_HOP==0)complete(g,PAIR_HOP,0);
    }
}
void guard_finish(guard *g){
    unsigned rem=g->pos%PAIR_HOP;
    if(rem){
        unsigned pad=PAIR_HOP-rem;
        memset(g->samples+g->pos,0,pad*sizeof(int16_t));
        g->pos+=pad;
        complete(g,rem,1);
    }else if(g->pos){
        unsigned n=g->pos/PAIR_HOP;
        (void)learn(g,g->candidate,n);
        release(g,n);
    }
    pair_drain(&g->s,g->model,check,g);
    ++g->finished;
    g->last_floor=g->floor;
    g->pos=g->ready=g->quiet_n=0;
    g->floor=0;
}

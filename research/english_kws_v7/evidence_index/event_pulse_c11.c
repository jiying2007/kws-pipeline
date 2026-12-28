#include "event_pulse_c11.h"
#include <math.h>
void kws_event_rearm_reset(kws_event_rearm *s){if(s){s->armed=0;s->previous_emission=0;s->previous_boundary=0;}}
int kws_event_rearm_tick(kws_event_rearm *s,double emission,double boundary){
 if(!s||!isfinite(emission)||!isfinite(boundary))return -1;
 const int e=emission>0,b=boundary>0;
 if(b&&!s->previous_boundary)s->armed=1;
 int fired=e&&!s->previous_emission&&s->armed;
 if(fired)s->armed=0;
 s->previous_emission=e;s->previous_boundary=b;return fired;
}
int kws_event_head_tick(const double *x,size_t n,const double *mu,const double *sd,const double *w1,const double *b1,size_t nh,const double *w2,const double *b2,double *scratch,double *out){
 if(!x||!n||!mu||!sd||!w1||!b1||!nh||!w2||!b2||!scratch||!out)return -1;
 for(size_t i=0;i<n;i++)if(!isfinite(x[i])||!isfinite(mu[i])||!isfinite(sd[i])||sd[i]<=0)return -1;
 for(size_t j=0;j<nh;j++){
  double v=b1[j];
  for(size_t i=0;i<n;i++){double norm=(x[i]-mu[i])/sd[i];norm=fmax(-8.,fmin(8.,norm));v+=norm*w1[i*nh+j];}
  if(!isfinite(v))return -1;
  scratch[j]=tanh(v);
 }
 for(size_t j=0;j<2;j++){double v=b2[j];for(size_t i=0;i<nh;i++)v+=scratch[i]*w2[i*2+j];if(!isfinite(v))return -1;out[j]=v;}
 return 0;
}
int kws_event_compete(double role,double rival,double *out){
 if(!out||!isfinite(role)||!isfinite(rival)||!isfinite(role-rival))return -1;
 *out=fmin(role,role-rival);return 0;
}

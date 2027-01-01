/* Finite strict-final-blank log-space TDT DP, sigma=0; same arc order as Python. */
#include <math.h>
#include <stdlib.h>
static inline double add(double a, double b) {
 if (isinf(a) && a<0) return b;
 if (isinf(b) && b<0) return a;
 if(a<b){double x=a;a=b;b=x;}
 return a+log1p(exp(b-a));
}
double tdt_mass(const double *blank,const double *lab,const double *dur,int T,int U,int D){
 if(T<1 || U<1 || D<1 || T>128 || U>128 || D>16)return NAN;
 double v[(T+1)*U]; for(int i=0;i<(T+1)*U;i++)v[i]=-INFINITY;v[0]=0;
 for(int t=0;t<T;t++)for(int u=0;u<U;u++){
  int x=t*U+u;double z=v[x];if(!isfinite(z))continue;
  for(int d=0;d<D;d++){
   int e=t+d;if(e>T)continue;double w=dur[x*D+d];
   if(d>0 && (e<T || u==U-1))v[e*U+u]=add(v[e*U+u],z+blank[x]+w);
   if(u<U-1 && e<T)v[e*U+u+1]=add(v[e*U+u+1],z+lab[x]+w);
  }
 }
 return v[T*U+U-1];
}

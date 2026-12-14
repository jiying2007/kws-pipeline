/* Fixed-memory temporal patch classifier. No token metadata or duration hints. */
#include "pair.h"
#include <math.h>
#include <string.h>
#include <float.h>

static int clip_index(int i, int n) { return i < 0 ? 0 : i >= n ? n-1 : i; }

void pair_score(const float *z, int n, const float *w, float scores[24])
{
    enum { D=20, F=PAIR_FILTERS, H=PAIR_BANDS };
    memset(scores, 0, PAIR_SCORES*sizeof(float));
    if (n < 1 || n > PAIR_MAX) return;
    double cm[H]={0}, fm[PAIR_MAX], global=0, peak=0;
    float x[PAIR_MAX][D], pooled[PAIR_DIM]={0};
    for (int i=0; i<n*H; ++i) {
        if (!isfinite(z[i]) || z[i]<0) return;
        if (peak < z[i]) peak=z[i];
    }
    const double floor_p=peak*1.e-6+1.e-14;
    for (int i=0; i<n; ++i) {
        double sum=0;
        for (int j=0; j<H; ++j) {
            double v=log(fmax(floor_p,z[i*H+j]));
            cm[j]+=v;
            sum+=v;
        }
        fm[i]=sum/H;
        global+=sum;
    }
    global/=n*H;
    for (int i=0; i<n; ++i) {
        for (int j=0; j<D; ++j) {
            double v=0;
            for (int c=2*j; c<2*j+2; ++c)
                v+=log(fmax(floor_p,z[i*H+c]))-.75*cm[c]/n-.25*global;
            x[i][j]=(float)(.5*v-.45*(fm[i]-global));
        }
    }
    int lo[8],hi[8];
    for (int i=0; i<8; ++i) {
        lo[i]=i==0 ? 0 : (2*i-1)*n/16;
        hi[i]=i==7 ? n : ((2*i+3)*n+15)/16;
        for (int a=0; a<F; ++a) pooled[(2*i+1)*F+a]=-FLT_MAX;
    }
    for (int i=0; i<n; ++i) {
        float p[5*D];
        double mag=0;
        for (int k=0; k<5; ++k) {
            const float *r=x[clip_index(i+2*k-4,n)];
            for (int j=0; j<D; ++j) {
                p[k*D+j]=r[j];
                mag+=(double)r[j]*r[j];
            }
        }
        const double scale=1./sqrt(mag/100+.3);
        for (int a=0; a<F; ++a) {
            double v=0;
            for (int k=0; k<100; ++k)
                v+=(double)p[k]*w[a*100+k];
            float q=(float)(v*scale);
            for (int b=0; b<8; ++b) {
                if (i<lo[b] || i>=hi[b]) continue;
                int j=2*b*F+a;
                pooled[j]+=q;
                if (q>pooled[j+F]) pooled[j+F]=q;
            }
        }
    }
    for (int b=0; b<8; ++b)
        for (int a=0; a<F; ++a) pooled[2*b*F+a]/=(hi[b]-lo[b]);
    for (int arm=0; arm<2; ++arm) {
        double dot[PAIR_CLASSES]={0}, norm=1.e-12;
        const float *rows=w+PAIR_SHARED+arm*PAIR_CLASSES*PAIR_STRIDE;
        for (int j=0; j<PAIR_DIM; ++j) {
            int b=j/(2*F);
            double gain=arm ? (b>=1 && b<5 ? 1.6 : 1.) : (b>=2 && b<7 ? 1.45 : 1.);
            double v=((double)pooled[j]-w[F*100+j])*gain*((j/F)%2 ? .85 : 1.);
            norm+=v*v;
            for (int a=0; a<PAIR_CLASSES; ++a)
                dot[a]+=v*rows[a*PAIR_STRIDE+j];
        }
        double scale=1./sqrt(norm);
        for (int a=0; a<PAIR_CLASSES; ++a)
            scores[arm*PAIR_CLASSES+a]=(float)(dot[a]*scale+rows[a*PAIR_STRIDE+PAIR_DIM]);
    }
    for (int i=0; i<PAIR_SCORES; ++i) {
        if (!isfinite(scores[i])) {
            memset(scores, 0, PAIR_SCORES*sizeof(float));
            return;
        }
    }
}

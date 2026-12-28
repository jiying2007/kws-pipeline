#include "ctc_occurrence_runtime.h"
#include <math.h>
#include <string.h>
#include <stdint.h>
int kws_occurrence_init(kws_occurrence_state *s, size_t states, size_t classes,
                        const uint16_t *dest, double *prev, double *next) {
    if (!s || !dest || !prev || !next || prev == next || !states || states > UINT16_MAX ||
        classes < 2 || states > SIZE_MAX / classes / sizeof(double)) return -1;
    for (size_t i=0;i<states*(classes-1);++i) if (dest[i]>states) return -1;
    s->states=states; s->classes=classes; s->dest=dest; s->prev=prev; s->next=next; s->accepted=0.;
    memset(prev,0,states*classes*sizeof(double)); memset(next,0,states*classes*sizeof(double));
    prev[0]=1.; return 0;
}
int kws_occurrence_step(kws_occurrence_state *s, const double *prob, double *accepted) {
    if (!s || !prob || !accepted || !s->prev || !s->next || !s->dest || !s->states || s->classes<2) return -1;
    const size_t S=s->states, C=s->classes;double sum=0.;
    for (size_t c=0;c<C;++c) {if (!isfinite(prob[c]) || prob[c]<0.) return -1;sum+=prob[c];}
    if (fabs(sum-1.)>1e-9) return -1;
    memset(s->next,0,S*C*sizeof(double));double a=s->accepted;
    for (size_t i=0;i<S;++i) {
        const double *old=s->prev+i*C;double total=0.;
        for (size_t c=0;c<C;++c) total+=old[c];
        s->next[i*C]+=total*prob[0];
        for (size_t c=1;c<C;++c) {
            s->next[i*C+c]+=old[c]*prob[c];
            double delta=(total-old[c])*prob[c];if (delta<0.)delta=0.;
            size_t d=s->dest[i*(C-1)+(c-1)];
            if (d==S) a+=delta;
            else s->next[d*C+c]+=delta;
        }
    }
    double mass=a;for (size_t i=0;i<S*C;++i)mass+=s->next[i];
    if (!isfinite(mass)||fabs(mass-1.)>1e-8) return -1;
    double *tmp=s->prev;s->prev=s->next;s->next=tmp;s->accepted=a;*accepted=fmin(1.,fmax(0.,a));return 0;
}
int kws_occurrence_frames(kws_occurrence_state *s, const double *probs, size_t frames, double *out) {
    if (!s || !probs || !out || s->classes < 2 || frames > SIZE_MAX/s->classes) return -1;
    for (size_t t=0;t<frames;++t) if (kws_occurrence_step(s,probs+t*s->classes,out+t)) return -1;
    return 0;
}

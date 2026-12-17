/* Research Gate48. State survives adjacent 300 ms chunks, never a PCM reset. */
#pragma once
#include <math.h>

static inline void step48(float state[2][3], const float q[10][5], float out[2]) {
    for (unsigned k=0;k<2;k++) {
        float *v=state[k],end=0;
        for (unsigned i=0;i<10;i++) {
            const float *p=q[i];
            /* Reverse order keeps a frame from supplying two syllables. */
            end+=v[2]*p[4];
            v[2]=fminf(1.f,.92f*v[2]+v[1]*p[3]);
            v[1]=fminf(1.f,.92f*v[1]+v[0]*p[k?4:2]);
            v[0]=fminf(1.f,.92f*v[0]+p[k?3:1]);
        }
        out[k]=sqrtf(sqrtf(fminf(1.f,end)));
    }
}

static inline unsigned select48(const float score[2],const float limits[4],float *value) {
    unsigned k=score[1]>score[0];
    if (!(score[k]>=.65f && score[k]<=1.f && limits[k]<=(k?.70f:.50f) &&
          limits[k+2]<=(k?.50f:.60f))) return 0;
    *value=score[k];
    return k+1;
}

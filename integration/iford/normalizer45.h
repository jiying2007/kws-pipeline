/* Normalize the selected logits against the full vocabulary. Inputs must be finite.
 * At most 2600*exp(-20) omitted mass relative to the largest term. */
#pragma once
#include <math.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

static inline void posterior45(const float *row, float p[5]) {
    static const unsigned ids[]={0,1027,1401,1462,2093};
    float top=row[2600], sum=0.f;
#ifdef __ARM_NEON
    float32x4_t peak=vdupq_n_f32(top);
    for (unsigned j=0; j<2600; j+=4)
        peak=vmaxq_f32(peak,vld1q_f32(row+j));
    float32x2_t two=vmax_f32(vget_low_f32(peak),vget_high_f32(peak));
    top=vget_lane_f32(vpmax_f32(two,two),0);
#else
    for (unsigned j=0;j<2600;++j) if (row[j]>top) top=row[j];
#endif
    unsigned j=0;
#if defined(IFORD_GATE46) && defined(__ARM_NEON)
    /* Skip entire groups below the existing cutoff. Keep summation order. */
    for (;j+16<=2601;j+=16) {
        float32x4_t hi=vmaxq_f32(vld1q_f32(row+j),vld1q_f32(row+j+4));
        hi=vmaxq_f32(hi,vmaxq_f32(vld1q_f32(row+j+8),vld1q_f32(row+j+12)));
        float32x2_t h=vmax_f32(vget_low_f32(hi),vget_high_f32(hi));
        if (vget_lane_f32(vpmax_f32(h,h),0)-top < -20.f) continue;
        for (unsigned k=0;k<16;k++) {
            float d=row[j+k]-top;
            if (d>=-20.f) sum+=expf(d);
        }
    }
#endif
    for (;j<2601;++j) {
        float d=row[j]-top;
        if (d>=-20.f) sum+=expf(d);
    }
    for (unsigned j=0;j<5;++j) p[j]=expf(row[ids[j]]-top)/sum;
}

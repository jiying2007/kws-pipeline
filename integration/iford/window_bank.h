/* SPDX-License-Identifier: Apache-2.0
 * Adapted from R1 core/reference64_fbank.c. Preserve the binary64 operation
 * order, use the bank's own FFT scratch, and skip zero-weight mel tails. */
#pragma once
#include <float.h>
#include "vendor/fft_twiddles_f64.h"

typedef struct {
    r1d_fbank_fbank bank;
    unsigned first[80], limit[80];
} window_bank;

static void find_spans(window_bank *w) {
    for (unsigned m=0; m<80; ++m) {
        const double *row = w->bank.tables->mel + 257*m;
        unsigned lo=0, hi=257;
        while (lo < hi && !row[lo]) ++lo;
        while (hi > lo && !row[hi-1]) --hi;
        w->first[m] = lo;
        w->limit[m] = hi;
    }
}

static int sparse_frame(void *user, const int16_t pcm[400], double row[80]) {
    window_bank *w = user;
    const r1d_fbank_tables *tables = w->bank.tables;
    double *re = w->bank.re, *im = w->bank.im;
    int sum=0;
    for (unsigned i=0; i<400; ++i) sum += pcm[i];
    double mean = sum/400.0;
    memset(im, 0, sizeof w->bank.im);
    memset(re+400, 0, 112*sizeof(double));
    double previous = pcm[0]-mean;
    for (unsigned i=0; i<400; ++i) {
        double v = pcm[i]-mean;
        re[i] = (v-.97*previous)*tables->povey[i];
        previous = v;
    }
    for (unsigned i=1, j=0; i<512; ++i) {
        unsigned bit=256;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (j > i) {
            double tmp = re[i];
            re[i] = re[j];
            re[j] = tmp;
        }
    }
    for (unsigned half=1; half<512; half*=2) {
        unsigned step = 256/half;
        for (unsigned base=0; base<512; base+=2*half) {
            for (unsigned k=0; k<half; ++k) {
                unsigned a=base+k, b=a+half;
                double c=r1d_fft_cos64[k*step], s=r1d_fft_sin64[k*step];
                double vr=re[b]*c-im[b]*s, vi=re[b]*s+im[b]*c;
                re[b]=re[a]-vr; im[b]=im[a]-vi;
                re[a]+=vr; im[a]+=vi;
            }
        }
    }
    for (unsigned k=0; k<257; ++k) {
        double v = hypot(re[k], im[k]);
        re[k] = v*v;
        if (!isfinite(re[k])) return R1DCF_FBANK_NONFINITE;
    }
    for (unsigned m=0; m<80; ++m) {
        const double *weights = tables->mel + 257*m;
        double energy=0;
        for (unsigned k=w->first[m]; k<w->limit[m]; ++k)
            energy += weights[k]*re[k];
        row[m] = log(fmax(energy, FLT_EPSILON));
        if (!isfinite(row[m])) return R1DCF_FBANK_NONFINITE;
    }
    return 0;
}

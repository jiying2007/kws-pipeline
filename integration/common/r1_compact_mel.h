/* SPDX-License-Identifier: Apache-2.0
 * Private R1 frontend. Input bytes must already pass the SDK hash check. */
#ifndef R1_COMPACT_MEL_H
#define R1_COMPACT_MEL_H

#include "reference64_fbank.h"
#include <string.h>

#define R1_MEL_MAGIC UINT32_C(0x524d454c)
typedef struct {
    uint32_t magic;
    uint16_t first[80], offset[81];
    double povey[400], weights[501];
    double re[512], im[512];
} r1_mel_bank;

static inline int r1_mel_init(r1_mel_bank *s, const unsigned char *data, size_t bytes) {
    if (!s || !data || bytes != (400+80*257)*sizeof(float)) return R1DCF_FBANK_ARGUMENT;
    s->magic = 0;
    unsigned n = 0;
    for (unsigned i = 0; i < 400; ++i) {
        float value;
        memcpy(&value, data + i*sizeof(value), sizeof(value));
        if (!(value >= 0 && value <= 1)) return R1DCF_FBANK_TABLE;
        s->povey[i] = value;
    }
    if (s->povey[0] || s->povey[399]) return R1DCF_FBANK_TABLE;
    s->offset[0] = 0;
    for (unsigned m = 0; m < 80; ++m) {
        unsigned begin = n;
        for (unsigned k = 0; k < 257; ++k) {
            float value;
            memcpy(&value, data + (400 + m*257 + k)*sizeof(value), sizeof(value));
            if (value == 0) continue;
            if (!(value > 0 && value <= 1) || k == 256 || n >= 501)
                return R1DCF_FBANK_TABLE;
            if (n == begin) s->first[m] = (uint16_t)k;
            if (k != s->first[m] + (n - begin)) return R1DCF_FBANK_TABLE;
            s->weights[n++] = value;
        }
        if (n == begin) return R1DCF_FBANK_TABLE;
        s->offset[m+1] = (uint16_t)n;
    }
    if (n != 501) return R1DCF_FBANK_TABLE;
    s->magic = R1_MEL_MAGIC;
    return R1DCF_FBANK_OK;
}

int r1_mel_frame(r1_mel_bank *, const int16_t [400], double [80], r1d_fbank_trace *);
#endif

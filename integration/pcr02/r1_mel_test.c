#include "r1_mel.h"
#ifdef PCR02_TEST_QUANT_FLOOR
#include "r1_quant_floor.h"
#endif
#include "frontend.inc"
#include <stdio.h>

static double dense[400 + 80*257];
static r1d_fbank_fbank ref;
static r1_mel_bank band;
static r1d_fbank_trace a, b;
static unsigned char scratch[sizeof(frontend_data)];

#ifdef PCR02_TEST_SPARSE_SILENCE
static int check_silence(void) {
    int16_t frame[400] = {0};
    double expected[80], row[80];
    if (r1d_fbank_fbank_frame(&ref,frame,expected,NULL) ||
        !r1_silent_row(&band,frame,row) || memcmp(row,expected,sizeof row)) return 1;
    for (int sign = -1; sign <= 1; sign += 2) {
        for (unsigned i = 0; i < 400; ++i) {
            frame[i] = sign;
#ifdef PCR02_R1_ZERO_MEL
            if (r1_silent_row(&band,frame,row)) return 1;
#else
            memset(row,0,sizeof row);
            if (!r1_silent_row(&band,frame,row) || memcmp(row,expected,sizeof row)) return 1;
#endif
            frame[(i+1)%400] = -sign;
            if (r1_silent_row(&band,frame,row)) return 1;
            frame[(i+1)%400] = 0;
            frame[i] = sign*2;
            if (r1_silent_row(&band,frame,row)) return 1;
            frame[i] = 0;
        }
    }
    frame[399] = INT16_MIN;
    return r1_silent_row(&band,frame,row) || memcmp(row,expected,sizeof row);
}
#endif

static int rejects(unsigned index, float value) {
    memcpy(scratch,frontend_data,sizeof(scratch));
    memcpy(scratch+index*sizeof(value),&value,sizeof(value));
    return r1_mel_init(&band,scratch,sizeof(scratch)) == R1DCF_FBANK_TABLE && !band.magic;
}

static int compare(const int16_t pcm[400]) {
    double x[80], y[80];
    /* A previous transform must not leak imaginary values into the next. */
    for (unsigned i = 0; i < 512; ++i) band.im[i] = (double)i + 1;
    return r1d_fbank_fbank_frame(&ref, pcm, x, &a) ||
           r1_mel_frame(&band, pcm, y, &b) ||
           memcmp(ref.im, band.im, sizeof(band.im)) ||
           memcmp(ref.re, band.re, sizeof(band.re)) ||
           memcmp(x, y, sizeof(x)) || memcmp(&a, &b, sizeof(a));
}

#ifdef PCR02_TEST_QUANT_FLOOR
static int check_floor(void) {
    double threshold[80], row[80];
    r1_quant_init(&band, threshold);
#ifdef PCR02_R1_ZERO_MEL
    int16_t frame[400] = {0};
    unsigned run = 0;
    for (unsigned i = 1; i <= 12; ++i) {
        if (!r1_sustained_zero(&band,frame,row,threshold,&run)) return 1;
        for (unsigned m = 0; m < 80; ++m)
            if (row[m] != (i < 10 ? log(FLT_EPSILON) : threshold[m])) return 1;
    }
    frame[399] = -1;
    if (run != 10 || r1_sustained_zero(&band,frame,row,threshold,&run) || run) return 1;
    frame[399] = 0;
    if (!r1_sustained_zero(&band,frame,row,threshold,&run) || run != 1) return 1;
#endif
    /* Independent dense check: sum squared complex responses to each
     * unit impulse, without the frame-mean correction in the real input. */
    double power[257] = {0};
    for (unsigned k = 0; k < 257; ++k) {
        double theta = 2*acos(-1.0)*k/512;
        for (unsigned i = 0; i < 399; ++i) {
            double r = dense[i] - 0.97*dense[i+1]*cos(theta);
            double im = 0.97*dense[i+1]*sin(theta);
            power[k] += (r*r + im*im)/12;
        }
    }
    for (unsigned m = 0; m < 80; ++m) {
        double expected = 0;
        for (unsigned k = 0; k < 257; ++k)
            expected += power[k]*dense[400 + 257*m + k];
        if (!isfinite(threshold[m]) || fabs(log(expected)-threshold[m]) > 1e-9) return 1;
        row[m] = threshold[m] + (m%2 ? 1 : -1);
    }
    r1_quant_apply(threshold, row);
    r1_quant_apply(threshold, row);
    for (unsigned m = 0; m < 80; ++m)
        if (row[m] != threshold[m] + m%2) return 1;
    return 0;
}
#endif

int main(int argc, char **argv) {
    int16_t pcm[400] = {0};
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--self-test"))) return 2;
    if (!r1_mel_init(&band,scratch,sizeof(scratch)) ||
        !r1_mel_init(&band,frontend_data,sizeof(scratch)-1)) return 3;
    if (!rejects(0,1) || !rejects(399,NAN) || !rejects(400,-1) ||
        !rejects(401,INFINITY) || !rejects(400+256,1) || !rejects(400+255,1)) return 3;
    for (unsigned i=0; i<400+80*257; ++i) {
        float v;
        memcpy(&v,frontend_data+4*i,4);
        dense[i]=v;
    }
    r1d_fbank_tables t = {R1DCF_TABLE_SCHEMA,400,80*257,dense,dense+400};
    if (r1d_fbank_fbank_init(&ref,&t) ||
        r1_mel_init(&band,frontend_data,sizeof(frontend_data))) return 4;
    unsigned long count = 0;
#ifdef PCR02_TEST_SPARSE_SILENCE
    if (check_silence()) return 11;
#endif
#ifdef PCR02_TEST_QUANT_FLOOR
    if (check_floor()) return 10;
#endif
    if (argc == 2) {
        if (compare(pcm)) return 5;
        uint32_t seed = 42;
        for (unsigned i=0; i<1000; ++i) {
            for (unsigned k=0; k<400; ++k) {
                seed = seed*1664525u + 1013904223u;
                pcm[k] = i ? (int16_t)((int)(seed>>16)-32768) : (k%2 ? INT16_MIN : INT16_MAX);
            }
            if (compare(pcm)) return 6;
        }
        count=1001;
    } else {
        if (fread(pcm,1,sizeof(pcm),stdin) != sizeof(pcm)) return 7;
        size_t bytes;
        do {
            if (compare(pcm)) return 8;
            ++count;
            memmove(pcm,pcm+160,240*sizeof(*pcm));
            bytes = fread(pcm+240,1,320,stdin);
        } while (bytes == 320);
        if (bytes % 2 || ferror(stdin)) return 9;
    }
    printf("frames=%lu dense=%zu compact=%zu\n", count, sizeof(ref)+sizeof(t)+sizeof(dense), sizeof(band));
    return 0;
}

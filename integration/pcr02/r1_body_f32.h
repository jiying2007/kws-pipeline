/* SPDX-License-Identifier: Apache-2.0
 * Event-only experimental body. Keep the original row-major weight image.
 * Four lanes on both host and ARM, no fused multiply-add. */
#include <float.h>
#ifdef PCR02_F32_ZERO4_CHECK
#include <stdio.h>
#endif
#include <math.h>
#ifdef PCR02_F32_LANES
#include <string.h>
#endif
#ifdef PCR02_F32_NEON
#include <arm_neon.h>
#ifdef PCR02_F32_MLA
#ifndef __arm__
#error "VMLA experiment requires AArch32"
#endif
#endif
static inline float32x4_t r1_mac(float32x4_t a, float32x4_t v, const float *w) {
#ifdef PCR02_F32_MLA
    return vmlaq_f32(a, v, vld1q_f32(w));
#else
    return vaddq_f32(a, vmulq_f32(v, vld1q_f32(w)));
#endif
}
#endif

#if defined(PCR02_F32_LANES) && defined(PCR02_F32_NEON)
/* ARMv7 NEON flushes subnormals. Preserve the original scalar tail
 * and scalar pairwise additions, including cancellation to subnormal. */
static inline double r1_finish_row(float32x4_t v, const float *in,
                                   const float *w, int tail, double bias) {
    float a = vgetq_lane_f32(v,0), b = vgetq_lane_f32(v,1);
    float c = vgetq_lane_f32(v,2), d = vgetq_lane_f32(v,3);
    if (tail >= 1) a += in[0]*w[0];
    if (tail >= 2) b += in[1]*w[1];
    if (tail >= 3) c += in[2]*w[2];
    return (double)((a+b)+(c+d)) + bias;
}
#endif

static int r1_body_f32(const double *x, double *y, const float *w, const float *b,
                       int ni, int no) {
    if (ni < 1 || ni > 400 || no < 1 || no > 250) return -1;
    float in[400];
    for (int i = 0; i < ni; ++i) {
        if (!(fabs(x[i]) <= FLT_MAX)) return -1;
        in[i] = (float)x[i];
    }
    int o = 0;
#ifdef PCR02_F32_NEON
#ifdef PCR02_F32_ZERO4
    /* Only the 250-input ReLU projections. Finite weights are checked at load.
     * Keep original lane indices, both scalar tails and row order. */
    unsigned char active[250/4];
    int count = 0;
    if (ni == 250) {
        for (int j = 0; j < 248; j += 4) {
            uint32x4_t bits = vreinterpretq_u32_f32(vabsq_f32(vld1q_f32(in+j)));
            uint32x2_t pair = vorr_u32(vget_low_u32(bits), vget_high_u32(bits));
            if (vget_lane_u32(pair, 0) | vget_lane_u32(pair, 1))
                active[count++] = (unsigned char)j;
        }
#ifdef PCR02_F32_ROWS8
        /* The sparse projections have 128 or 140 outputs. Preserve each
         * lane's original reduction order, then use the four-row remainder. */
        for (; o + 8 <= no; o += 8) {
            const float *r = w + o * 250;
            float32x4_t v0 = vdupq_n_f32(0), v1 = v0, v2 = v0, v3 = v0;
            float32x4_t v4 = v0, v5 = v0, v6 = v0, v7 = v0;
            for (int k = 0; k < count; ++k) {
                int j = active[k];
                float32x4_t v = vld1q_f32(in + j);
                const float *p = r + j;
                v0 = r1_mac(v0, v, p);
                v1 = r1_mac(v1, v, p + 250);
                v2 = r1_mac(v2, v, p + 500);
                v3 = r1_mac(v3, v, p + 750);
                v4 = r1_mac(v4, v, p + 1000);
                v5 = r1_mac(v5, v, p + 1250);
                v6 = r1_mac(v6, v, p + 1500);
                v7 = r1_mac(v7, v, p + 1750);
            }
            const float *tail = r + 248;
            y[o+0] = r1_finish_row(v0, in+248, tail+0, 2, b ? b[o+0] : 0.0);
            y[o+1] = r1_finish_row(v1, in+248, tail+250, 2, b ? b[o+1] : 0.0);
            y[o+2] = r1_finish_row(v2, in+248, tail+500, 2, b ? b[o+2] : 0.0);
            y[o+3] = r1_finish_row(v3, in+248, tail+750, 2, b ? b[o+3] : 0.0);
            y[o+4] = r1_finish_row(v4, in+248, tail+1000, 2, b ? b[o+4] : 0.0);
            y[o+5] = r1_finish_row(v5, in+248, tail+1250, 2, b ? b[o+5] : 0.0);
            y[o+6] = r1_finish_row(v6, in+248, tail+1500, 2, b ? b[o+6] : 0.0);
            y[o+7] = r1_finish_row(v7, in+248, tail+1750, 2, b ? b[o+7] : 0.0);
        }
#endif
    }
#endif
    for (; o + 4 <= no; o += 4) {
        const float *r = w + o * ni;
        float32x4_t a = vdupq_n_f32(0), c = a, d = a, e = a;
        int i = 0;
#ifdef PCR02_F32_ZERO4
        if (ni == 250) {
            for (int k = 0; k < count; ++k) {
                int j = active[k];
                float32x4_t v = vld1q_f32(in + j);
                a = r1_mac(a, v, r + j);
                c = r1_mac(c, v, r + ni + j);
                d = r1_mac(d, v, r + 2*ni + j);
                e = r1_mac(e, v, r + 3*ni + j);
            }
            i = 248;
        }
#endif
        for (; i + 4 <= ni; i += 4) {
            float32x4_t v = vld1q_f32(in + i);
            a = r1_mac(a, v, r + i);
            c = r1_mac(c, v, r + ni + i);
            d = r1_mac(d, v, r + 2*ni + i);
            e = r1_mac(e, v, r + 3*ni + i);
        }
#ifdef PCR02_F32_LANES
        y[o]   = r1_finish_row(a, in+i, r+i,      ni-i, b ? b[o]   : 0.0);
        y[o+1] = r1_finish_row(c, in+i, r+ni+i,   ni-i, b ? b[o+1] : 0.0);
        y[o+2] = r1_finish_row(d, in+i, r+2*ni+i, ni-i, b ? b[o+2] : 0.0);
        y[o+3] = r1_finish_row(e, in+i, r+3*ni+i, ni-i, b ? b[o+3] : 0.0);
#else
        float lanes[4][4];
        vst1q_f32(lanes[0], a);
        vst1q_f32(lanes[1], c);
        vst1q_f32(lanes[2], d);
        vst1q_f32(lanes[3], e);
        for (int k = 0; k < 4; ++k) {
            float *s = lanes[k];
            for (int j = i; j < ni; ++j) s[j-i] += in[j] * r[k*ni+j];
            y[o+k] = (double)((s[0]+s[1]) + (s[2]+s[3])) + (b ? b[o+k] : 0.0);
        }
#endif
    }
#endif
    for (; o < no; ++o) {
        float s[4] = {0};
#ifdef PCR02_F32_LANES
        const float *r = w + o*ni;
        int i = 0;
#if (defined(__GNUC__) || defined(__clang__)) && !defined(PCR02_F32_NEON)
        typedef float vec4 __attribute__((vector_size(16)));
        vec4 acc = {0};
        for (; i + 4 <= ni; i += 4) {
            vec4 v, weights;
            memcpy(&v, in+i, sizeof(v));
            memcpy(&weights, r+i, sizeof(weights));
            acc += v * weights;
        }
        memcpy(s, &acc, sizeof(s));
#else
        for (; i + 4 <= ni; i += 4) {
            s[0] += in[i] * r[i];
            s[1] += in[i+1] * r[i+1];
            s[2] += in[i+2] * r[i+2];
            s[3] += in[i+3] * r[i+3];
        }
#endif
        for (int j = i; j < ni; ++j) s[j-i] += in[j] * r[j];
#else
        for (int i = 0; i < ni; ++i) s[i & 3] += in[i] * w[o*ni+i];
#endif
        y[o] = (double)((s[0]+s[1]) + (s[2]+s[3])) + (b ? b[o] : 0.0);
    }
#ifdef PCR02_F32_ZERO4_CHECK
    if (ni == 250) {
        for (int row = 0; row < no - no%4; ++row) {
            const float *r = w + row*ni;
            float32x4_t ref = vdupq_n_f32(0);
            for (int j = 0; j < 248; j += 4)
                ref = r1_mac(ref, vld1q_f32(in+j), r+j);
            double full = r1_finish_row(ref, in+248, r+248, 2, b ? b[row] : 0.0);
            if (memcmp(&full, y+row, sizeof(full))) return -1;
        }
        fprintf(stderr, "R1_ZERO4 %d %d\n", no, count);
    }
#endif
    for (int j = 0; j < no; ++j) {
        if (!isfinite(y[j])) return -1;
#ifdef PCR02_R1_AUDIT
        double ref = 0, scale = 0;
        for (int i = 0; i < ni; ++i) {
            const double term = x[i] * w[j*ni+i];
            ref += term;
            scale += fabs(term);
        }
        if (b) ref += b[j];
        if (fabs(y[j] - ref) > 1e-5 * scale + 1e-30) return -1;
#endif
    }
    return 0;
}

/* A NULL screen means the caller requested dense scores. */
static int r1_select_body(int event_only, const double *x, double *y,
                          const float *w, const float *b, int ni, int no) {
    if (event_only) return r1_body_f32(x, y, w, b, ni, no);
    affine(x, y, w, b, ni, no);
    return 0;
}

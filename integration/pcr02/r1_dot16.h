/* SPDX-License-Identifier: Apache-2.0
 * PCR02 event-only research head. All products and all partial sums
 * fit signed 32 bits, even if a test uses both signed minima. */
#ifndef PCR02_R1_DOT16_H
#define PCR02_R1_DOT16_H
#include <stdint.h>
#include <string.h>
_Static_assert(R1_I16_HIDDEN == 140, "Expected the pinned R1 head");
_Static_assert(140 * 32768 * 128 < INT32_MAX, "Partial sum overflow");

#if defined(R1_I16_USE_NEON)
#include <arm_neon.h>
static inline int32_t integer_dot(const int16_t *x, const int8_t *w) {
    int32x4_t a = vdupq_n_s32(0), b = a, c = a, d = a;
    for (unsigned i = 0; i < 128; i += 16) {
        int8x16_t row = vld1q_s8(w+i);
        int16x8_t lo = vmovl_s8(vget_low_s8(row)), hi = vmovl_s8(vget_high_s8(row));
        int16x8_t left = vld1q_s16(x+i), right = vld1q_s16(x+i+8);
        a = vmlal_s16(a, vget_low_s16(left), vget_low_s16(lo));
        b = vmlal_s16(b, vget_high_s16(left), vget_high_s16(lo));
        c = vmlal_s16(c, vget_low_s16(right), vget_low_s16(hi));
        d = vmlal_s16(d, vget_high_s16(right), vget_high_s16(hi));
    }
    int16x8_t tail = vmovl_s8(vld1_s8(w+128));
    int16x8_t last = vmovl_s8(vld1_s8(w+132));
    a = vmlal_s16(a, vld1_s16(x+128), vget_low_s16(tail));
    b = vmlal_s16(b, vld1_s16(x+132), vget_high_s16(tail));
    c = vmlal_s16(c, vld1_s16(x+136), vget_high_s16(last));
    int32x4_t sum = vaddq_s32(vaddq_s32(a,b), vaddq_s32(c,d));
    int32x2_t half = vadd_s32(vget_low_s32(sum), vget_high_s32(sum));
    return vget_lane_s32(vpadd_s32(half,half),0);
}
#elif defined(__SSE2__)
#include <emmintrin.h>
static inline __m128i r1_load16(const void *p) {
    __m128i v;
    memcpy(&v,p,16);
    return v;
}

static inline int32_t integer_dot(const int16_t *x, const int8_t *w) {
    __m128i a = _mm_setzero_si128(), b = a;
    for (unsigned i = 0; i < 128; i += 16) {
        __m128i row = r1_load16(w+i);
        __m128i sign = _mm_cmpgt_epi8(_mm_setzero_si128(),row);
        a = _mm_add_epi32(a,_mm_madd_epi16(r1_load16(x+i),_mm_unpacklo_epi8(row,sign)));
        b = _mm_add_epi32(b,_mm_madd_epi16(r1_load16(x+i+8),_mm_unpackhi_epi8(row,sign)));
    }
    /* Read only through column 139. No alignment or row padding required. */
    __m128i row = _mm_srli_si128(r1_load16(w+124),4);
    __m128i sign = _mm_cmpgt_epi8(_mm_setzero_si128(),row);
    __m128i last = _mm_setzero_si128();
    memcpy(&last,x+136,8);
    a = _mm_add_epi32(a,_mm_madd_epi16(r1_load16(x+128),_mm_unpacklo_epi8(row,sign)));
    b = _mm_add_epi32(b,_mm_madd_epi16(last,_mm_unpackhi_epi8(row,sign)));
    __m128i sum = _mm_add_epi32(a,b);
    sum = _mm_add_epi32(sum,_mm_srli_si128(sum,8));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum,_mm_srli_si128(sum,4)));
}
#else
#error "DOT16 requires the selected ARM NEON kernel or SSE2"
#endif
#endif

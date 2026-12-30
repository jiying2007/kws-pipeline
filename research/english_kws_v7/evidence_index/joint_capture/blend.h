#ifndef KWS_FIXED_BLEND_H
#define KWS_FIXED_BLEND_H
#include <stdint.h>
/* Nearest rounding, half away from zero. Convex blend stays in int16 range.
 * Explicit primary microphone; no tracking, no hidden gain or threshold. */
static inline int16_t kws_blend_3_1(int16_t a, int16_t b) {
    int32_t n = 3 * (int32_t)a + (int32_t)b;
    return (int16_t)(n >= 0 ? (n + 2) / 4 : -((-n + 2) / 4));
}
#endif

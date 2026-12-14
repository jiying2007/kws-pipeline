#ifndef KW_FRONT_H
#define KW_FRONT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* At 16 kHz, consume exactly 400 PCM16 samples and write 40 linear Mel
 * powers. The caller owns framing, the hop, and any logarithmic scaling.
 * No state is retained between calls. */
void kw_frame(const int16_t *pcm400, float *out40);

#ifdef __cplusplus
}
#endif
#endif

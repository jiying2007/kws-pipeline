#ifndef ENGLISH_V7_DEVICE_BINDING_SCORED_H
#define ENGLISH_V7_DEVICE_BINDING_SCORED_H

#include "v7_device_binding.h"
#include "v7_kws_scored.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Independent versioned record, little endian, with no native struct padding:
 * 8s KWV7S001, u32 keyword, u32 min_frames, u32 max_frames, u64 cooldown,
 * binary64 score_threshold, binary64 complete_margin, 3 x 64 ASCII hashes:
 * pack / active frontend / active firmware. Never accept KWV7BND1 here. */
#define EN_V7_SCORED_BINDING_BYTES 236u
int en_v7_scored_device_start(en_v7_kws_scored_stream *stream, en_v7_kws_model *model,
                               const void *pack, size_t pack_bytes,
                               const uint8_t *binding, size_t binding_bytes,
                               const en_v7_device_identity *device);
#ifdef __cplusplus
}
#endif

#endif

#ifndef KWS_WEAK_PHONE_V1_H
#define KWS_WEAK_PHONE_V1_H
#include <stddef.h>
#include <stdint.h>

/* Independent research identity: no legacy four-class pack/decoder accepted.
 * Caller-owned memory, no allocation or I/O in this library. NOT calibrated
 * FAR/FRR, source-qualified, or SSC305-qualified. */
#define EN_WP_CLASSES 26u
#define EN_WP_FFT 512u
#define EN_WP_WINDOW 400u
#define EN_WP_HOP 160u
#define EN_WP_MELS 40u
#define EN_WP_HIDDEN 96u
#define EN_WP_BLOCKS 4u
#define EN_WP_LEFT 4u
#define EN_WP_PARAMS 46010u
#define EN_WP_MEL_WEIGHTS (257u*40u)
#define EN_WP_FLOATS 56370u
#define EN_WP_HEADER_BYTES 160u
#define EN_WP_PACK_BYTES 225640u
#define EN_WP_MAX_FEED 16000u
#define EN_WP_MAX_SPAN 160u
#define EN_WP_COOLDOWN UINT64_C(16000)
#define EN_WP_MARGIN 1.0
#define EN_WP_DECODER_ID "weak-phone-greedy-run-peak-v1"
#define EN_WP_VOCAB_SHA256 "efea7dafa2393f2ec0b06eee371da02d832812378ea2f61d80ce48e909acc68b"

enum en_wp_status {
    EN_WP_OK=0, EN_WP_BAD_ARGUMENT=-200, EN_WP_BAD_MODEL=-201,
    EN_WP_BAD_STATE=-202, EN_WP_BAD_CLOCK=-203, EN_WP_BAD_NUMERIC=-204
};
typedef struct {
    uint32_t token;
    uint64_t first_frame, latest_frame;
    double peak_margin;
    uint32_t match_opportunity_consumed;
} en_wp_run;
typedef struct {
    uint32_t magic, candidate_id, previous_argmax, has_previous;
    size_t run_count;
    en_wp_run runs[7];
    uint64_t segment_start, next_frame, last_available_sample, last_event_sample;
    uint64_t events, suppressed;
    uint32_t has_last_available, has_last_event;
} en_wp_decoder;
typedef struct {
    uint32_t argmax;
    double margin;
    uint32_t emitted, cooldown_suppressed, candidate_id;
    uint64_t available_after_sample, trigger_frame, first_target_phone_frame;
    uint32_t span_frames, run_count;
    double run_peak_margins[7];
} en_wp_frame_result;
typedef struct {
    uint32_t magic, candidate_id;
    uint8_t vocabulary_sha256[32], protocol_sha256[32];
    float params[EN_WP_PARAMS];
    float mel[EN_WP_MEL_WEIGHTS], mean[EN_WP_MELS], scale[EN_WP_MELS];
} en_wp_model;
typedef struct {
    uint32_t magic;
    const en_wp_model *model;
    uint64_t next_sample, frame_index;
    size_t buffered;
    int16_t pending[EN_WP_FFT];
    float memory[EN_WP_BLOCKS][EN_WP_LEFT+1u][EN_WP_HIDDEN];
    float re[EN_WP_FFT], im[EN_WP_FFT];
    float tw_cos[EN_WP_FFT/2u], tw_sin[EN_WP_FFT/2u], hann[EN_WP_WINDOW];
    en_wp_decoder decoder;
} en_wp_stream;

/* Header: <8s15I32s32s28x. Fields: version1, header160, candidate1/2,
 * classes26,blank0,params46010,floats56370,sr16000,fft512,window400,
 * hop160,mels40,hidden96,blocks4,left4. Digests are exact file SHA-256.
 * The vocabulary is also fixed at compile time because phone IDs are fixed. */
int en_wp_model_load(en_wp_model *, const void *, size_t, uint32_t,
                     const uint8_t expected_vocabulary_sha256[32],
                     const uint8_t expected_protocol_sha256[32]);
size_t en_wp_model_bytes(void);
size_t en_wp_stream_bytes(void);
size_t en_wp_decoder_bytes(void);
size_t en_wp_frame_result_bytes(void);
int en_wp_decoder_init(en_wp_decoder *, uint32_t candidate_id);
int en_wp_decoder_reset(en_wp_decoder *, uint64_t new_segment_origin);
int en_wp_decoder_discontinuity(en_wp_decoder *, uint64_t new_segment_origin);
/* Strict full-26 argmax CTC collapse. Low-margin inserted phones are NOT
 * deleted. A completed suffix needs every run peak(top1-top2)>=1.0 and an
 * inclusive span<=160 frames. One opportunity per terminal run, including
 * cooldown-suppressed matches. Expiry retains argmax cache; reset clears all.
 * Invalid inputs leave both state and result unchanged. */
int en_wp_decoder_accept(en_wp_decoder *, const float logits[EN_WP_CLASSES],
                          uint64_t frame_index, uint64_t available_after_sample,
                          en_wp_frame_result *result);
int en_wp_stream_init(en_wp_stream *, const en_wp_model *);
int en_wp_stream_reset(en_wp_stream *);
int en_wp_stream_discontinuity(en_wp_stream *, uint64_t new_segment_origin);
typedef void (*en_wp_frame_callback)(void *, const float logits[EN_WP_CLASSES],
                                     uint64_t frame_index,
                                     uint64_t available_after_sample,
                                     const en_wp_frame_result *);
/* PCM16/16000, contiguous arbitrary chunks [1,16000], no trailing padding.
 * First information clock=segment_origin+512; hop=160. It is not word end. */
int en_wp_feed(en_wp_stream *, const int16_t *, size_t count,
                uint64_t first_sample, en_wp_frame_callback, void *);
#endif

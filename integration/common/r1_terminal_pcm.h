#ifndef R1_TERMINAL_PCM_H
#define R1_TERMINAL_PCM_H

#include <stddef.h>
#include <stdint.h>

#define R1_TERMINAL_PCM_V59_CUTOFF (-0.6f)

#ifdef __cplusplus
extern "C" {
#endif

enum {
    R1_TERMINAL_PCM_MAX = 64000,
    R1_TERMINAL_FFT = 1024,
    R1_TERMINAL_MEL = 21,
    R1_TERMINAL_WINDOW = 480,
    R1_TERMINAL_HOP = 160,
    R1_TERMINAL_RMS_FRAMES = R1_TERMINAL_PCM_MAX / R1_TERMINAL_HOP,
    R1_TERMINAL_SPECTRAL_FRAMES = 42
};

/* Caller-owned scratch for one worker. Initialize once before scoring. */
typedef struct {
    float hann[480];
    float twiddle_real[R1_TERMINAL_FFT / 2];
    float twiddle_imag[R1_TERMINAL_FFT / 2];
    uint16_t reversed[R1_TERMINAL_FFT / 2];
    uint8_t mel_bin[R1_TERMINAL_FFT / 2 + 1][2];
    float mel_weight[R1_TERMINAL_FFT / 2 + 1][2];
    float real[R1_TERMINAL_FFT / 2];
    float imag[R1_TERMINAL_FFT / 2];
    float rms[R1_TERMINAL_RMS_FRAMES];
    float ordered_rms[R1_TERMINAL_RMS_FRAMES];
    float spectral[R1_TERMINAL_SPECTRAL_FRAMES][R1_TERMINAL_MEL];
} r1_terminal_pcm;

typedef struct {
    float rms;
    float mel[R1_TERMINAL_MEL];
} r1_terminal_pcm_frame;

void r1_terminal_pcm_init(r1_terminal_pcm *state);

/* PCM and acoustic_end share the crop's sample clock at 16 kHz. The input
 * ends at the proposal-ready boundary. Return 1 for a valid score or 0 when
 * the caller should retain the original decision. The V59 cutoff is -0.6. */
int r1_terminal_pcm_score(r1_terminal_pcm *state, const int16_t *pcm,
                          size_t count, size_t acoustic_end, float *score);

/* Prepare one complete window. PCM starts at the aligned frame start. */
void r1_terminal_pcm_prepare_frame(r1_terminal_pcm *state,
    const int16_t pcm[R1_TERMINAL_WINDOW], r1_terminal_pcm_frame *frame);

/* Frames start at crop offset zero and advance by R1_TERMINAL_HOP. Give
 * the same crop length and end as the PCM entry. A linear view into a ring
 * is split at wrap. No frame may extend to or beyond the crop boundary. */
int r1_terminal_pcm_score_prepared(r1_terminal_pcm *state,
    const r1_terminal_pcm_frame *first, size_t first_count,
    const r1_terminal_pcm_frame *second, size_t second_count,
    size_t count, size_t acoustic_end, float *score);

#ifdef __cplusplus
}
#endif

#endif

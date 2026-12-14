#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct iford_kws iford_kws;
typedef void (*iford_hit)(void *ctx, unsigned stream, unsigned word,
                          unsigned end_sample, unsigned generation);
typedef struct {
    uint64_t sequence, capture_ms; /* first sample, monotonic */
    uint64_t due_ns; /* CLOCK_MONOTONIC availability, 0 = now */
    unsigned stream, end_sample, eof;
} iford_frame;

/* Dedicated process, one producer. Open reserves MI resources, PCM starts
 * disabled. Keep ctx and optional diagnostic trace alive through close.
 * The worker calls hit synchronously. Never close or block in hit. */
iford_kws *iford_kws_open(const char *model, uint32_t guard_pid,
                          iford_hit hit, void *ctx, FILE *trace);
void iford_kws_enable(iford_kws *, int enabled);
void iford_kws_reset(iford_kws *);
int iford_kws_current(iford_kws *, unsigned generation);
/* Copies 16 kHz mono S16LE. 1 accepted, 0 disabled, -1 dropped/reset,
 * -2 worker stopped (close required). */
int iford_kws_push(iford_kws *, iford_frame, const void *pcm, size_t bytes);
/* Join and release. drain=0 invalidates pending frames. Returns 0 on success. */
int iford_kws_close(iford_kws *, int drain);
#ifdef __cplusplus
}
#endif

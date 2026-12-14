#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct observer observer;
typedef struct {
    uint64_t sequence, capture_ms, due_ns;
    unsigned stream, end_sample, eof;
    uint64_t offered_ns; /* CLOCK_MONOTONIC immediately before obs_send */
} obs_stamp;
typedef struct {
    obs_stamp stamp;
    unsigned generation, count, depth;
    int16_t samples[1536];
} obs_frame;

/* One producer owns enable/cut/send/finish. Start disabled. Finish once,
 * then join the sole receiver before destruction. Never retain a FrameView. */
observer *obs_create(void);
void obs_enable(observer *, int enabled);
void obs_cut(observer *);
int obs_send(observer *, obs_stamp, const void *, size_t bytes);
void obs_finish(observer *);
int obs_receive(observer *, obs_frame *);
int obs_current(observer *, unsigned generation);
void obs_destroy(observer *);
#ifdef __cplusplus
}
#endif

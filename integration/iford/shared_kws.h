#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { unsigned word; float confidence; uint64_t end; } shared_result;
int shared_kws_open(void); /* channel id, or negative if unavailable */
int shared_kws_poll_open(void); /* -2 loading, -1 unavailable, otherwise channel */
void shared_kws_close(void);
int shared_kws_feed(const void *data, size_t bytes, uint64_t due, int reset, shared_result *out);
#ifdef __cplusplus
}
#endif

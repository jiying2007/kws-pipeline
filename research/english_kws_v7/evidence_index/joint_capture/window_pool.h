#ifndef KWS_WINDOW_POOL_H
#define KWS_WINDOW_POOL_H
#include <stddef.h>
/* x frames × channels float32; end inclusive; output bins × channels. */
int kws_window_pool(const float *x,size_t frames,size_t channels,size_t end,size_t length,size_t bins,float *out);
#endif

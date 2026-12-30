#include "window_pool.h"
#include <stdint.h>
int kws_window_pool(const float *x,size_t frames,size_t channels,size_t end,size_t length,size_t bins,float *out) {
    if (!x || !out || !frames || !channels || !bins || length<bins || end>=frames || length>end+1 || frames>SIZE_MAX/channels || bins>SIZE_MAX/channels || length>SIZE_MAX/bins) return -1;
    size_t start=end+1-length;
    for(size_t b=0;b<bins;b++){
        size_t lo=start+length*b/bins, hi=start+length*(b+1)/bins;
        for(size_t c=0;c<channels;c++){
            double sum=0;
            for(size_t t=lo;t<hi;t++)sum+=x[t*channels+c];
            out[b*channels+c]=(float)(sum/(double)(hi-lo));
        }
    }
    return 0;
}

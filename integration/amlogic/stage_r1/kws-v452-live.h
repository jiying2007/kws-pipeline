#ifndef KWS_V452_LIVE_H
#define KWS_V452_LIVE_H

#include <stddef.h>
#include <stdint.h>

struct v452_stream;
struct v452_event {
    uint64_t first;
    uint64_t last;
    uint64_t ready;
};

struct v452_stream *v452_open(const char *projection_path,unsigned fold,float raw_floor_offset);
int v452_feed(struct v452_stream *s,const unsigned char *bytes,size_t size,
              uint64_t watermark,struct v452_event *event);
void v452_close(struct v452_stream *s);

#endif

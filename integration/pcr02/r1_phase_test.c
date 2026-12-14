/* Compare actual R1 frontend contexts with three independent PCM sessions. */
#include "r1_phase.h"
#include "r1d_pcm.h"
#include "reference64_fbank.h"
#include "frontend.inc"
#include <stdio.h>

static double table[400 + 80*257];
static r1d_pcm pcm[4];
static r1d_fbank_fbank banks[4];
static r1_phase_grid grid;
static struct expected {
    unsigned lane, ready;
    uint64_t frame, end;
    double values[400];
} refs[3];

static int verify(void *user, unsigned lane, uint64_t frame, uint64_t end, const double *values) {
    (void)user;
    struct expected *r = &refs[lane];
    if (!r->ready || frame != r->frame || end != r->end ||
        memcmp(values, r->values, sizeof(r->values))) return -1;
    r->ready = 0;
    return 0;
}

static int receive(void *user, int type, uint64_t index, uint64_t center,
                   uint64_t end, int eof, const double *row) {
    (void)center;
    if (eof) return -1;
    if (!user)
        return type == R1DCF_EVENT_FBANK ? r1_phase_push(&grid,index,end,row,verify,NULL) : 0;
    if (type == R1DCF_EVENT_CONTEXT) {
        struct expected *r = user;
        if (r->ready) return -1;
        r->frame = index;
        r->end = end + r->lane * 160;
        r->ready = 1;
        memcpy(r->values, row, sizeof(r->values));
    }
    return 0;
}

int main(int argc, char **argv) {
    int self = argc == 2 && !strcmp(argv[1], "--self-test");
    if (argc != 1 && !self) return 2;
    _Static_assert(sizeof(frontend_data) == sizeof(table)/sizeof(double)*sizeof(float), "shape");
    for (size_t j = 0; j < sizeof(table)/sizeof(double); ++j) {
        float value;
        memcpy(&value, frontend_data + j*sizeof(float), sizeof(value));
        table[j] = value;
    }
    const r1d_fbank_tables desc = {R1DCF_TABLE_SCHEMA,400,80*257,table,table+400};
    if (!r1_phase_push(&grid,1,560,table,verify,NULL) ||
        !r1_phase_push(&grid,0,399,table,verify,NULL)) return 3;
    for (unsigned i = 0; i < 4; ++i) {
        if (i < 3) refs[i].lane = i;
        if (r1d_fbank_fbank_init(&banks[i],&desc) ||
            r1d_pcm_init(&pcm[i],r1d_fbank_fbank_callback,&banks[i],receive,
                         i < 3 ? &refs[i] : NULL)) return 4;
    }
    unsigned char buf[317];
    uint64_t pos = 0;
    for (;;) {
        size_t n;
        if (self) {
            if (pos >= 32002) break;
            n = 32002 - pos < sizeof(buf) ? (size_t)(32002 - pos) : sizeof(buf);
            for (size_t j=0; j<n; ++j) buf[j] = (unsigned char)((pos+j)*73u + (pos+j)/257);
        } else {
            n = fread(buf,1,sizeof(buf),stdin);
            if (!n) break;
        }
        for (unsigned i=0; i<4; ++i) {
            unsigned start = i < 3 ? i*320 : 0;
            if (pos+n <= start) continue;
            size_t skip = pos < start ? (size_t)(start-pos) : 0, consumed;
            if (r1d_pcm_feed(&pcm[i],buf+skip,n-skip,&consumed) || consumed != n-skip) return 5;
        }
        for (unsigned i=0; i<3; ++i) if (refs[i].ready) return 6;
        pos += n;
    }
    if ((!self && ferror(stdin)) || pos < 2080 || pos%2) return 7;
    uint64_t independent = 0, contexts = 0;
    for (unsigned i=0; i<4; ++i) {
        if (r1d_pcm_finish(&pcm[i])) return 8;
        if (i < 3) {
            independent += pcm[i].fbank_frames;
            contexts += pcm[i].context_accepted;
        }
    }
    if (grid.next != pcm[3].fbank_frames || contexts+2 != grid.next ||
        independent != grid.next*3-3) return 9;
    printf("bytes=%llu contexts=%llu independent=%llu shared=%llu grid_bytes=%zu\n",
           (unsigned long long)pos,(unsigned long long)contexts,(unsigned long long)independent,
           (unsigned long long)grid.next,sizeof(grid));
    return 0;
}

/* Compare sparse and reference R1 mel features with the same pinned tables. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "reference64_fbank.h"
#include "../integration/iford/window_bank.h"

int main(int argc, char **argv) {
    assert(argc == 2);
    FILE *f = fopen(argv[1], "rb");
    static float raw[20960];
    static double table[20960];
    assert(f && fread(raw, sizeof(float), 20960, f) == 20960);
    assert(fgetc(f) == EOF && !ferror(f));
    fclose(f);
    for (unsigned i=0; i<20960; ++i) table[i]=raw[i];
    const r1d_fbank_tables tables={R1DCF_TABLE_SCHEMA,400,20560,table,table+400};
    window_bank w;
    r1d_fbank_fbank ref;
    assert(!r1d_fbank_fbank_init(&ref, &tables));
    assert(!r1d_fbank_fbank_init(&w.bank, &tables));
    find_spans(&w);
    unsigned span=0;
    for (unsigned i=0; i<80; ++i) span += w.limit[i]-w.first[i];
    assert(span && span<20560);
    uint32_t seed=17;
    for (unsigned j=0; j<256; ++j) {
        int16_t pcm[400];
        for (unsigned i=0; i<400; ++i) {
            seed=1664525u*seed+1013904223u;
            pcm[i]=j==0 ? 0 : j==1 ? INT16_MAX : j==2 ? INT16_MIN :
                   j==3 ? (i==200 ? INT16_MIN : 0) : (int16_t)(seed>>16);
        }
        double a[80], b[80];
        assert(!r1d_fbank_fbank_callback(&ref, pcm, a));
        assert(!sparse_frame(&w, pcm, b));
        assert(!memcmp(a, b, sizeof a));
    }
    printf("exact frames=256 mel_bins=%u/20560\n", span);
}

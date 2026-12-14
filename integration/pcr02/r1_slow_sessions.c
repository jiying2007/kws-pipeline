/* Isolated research adapter regression. Input is the four-clip adjacent fixture. */
#include "pcr02_wake.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { fprintf(stderr, "line %d: %s\n", __LINE__, #condition); exit(1); } } while (0)
enum { CUT = 64000, TOTAL = 211200 };
static int16_t pcm[TOTAL], silence[TOTAL];
typedef struct { uint64_t sample; unsigned keyword; } Expected;
typedef struct {
    pcr02_wake *engine;
    const int16_t *input;
    unsigned count;
    Expected events[4];
} Stream;

static void record(void *context, const pcr02_hit *event) {
    Stream *stream = context;
    CHECK(stream->count < 4 && event->confidence == -1.f);
    CHECK(event->keyword_id == 1 || event->keyword_id == 2);
    CHECK(event->slot == 2-event->keyword_id);
    stream->events[stream->count++] = (Expected){event->end_sample, event->keyword_id};
}

static void expect(Stream *stream, unsigned n, const Expected *events) {
    CHECK(stream->count == n);
    for (unsigned i = 0; i < n; ++i) {
        CHECK(stream->events[i].sample == events[i].sample);
        CHECK(stream->events[i].keyword == events[i].keyword);
    }
}

static void *finish(void *arg) {
    Stream *stream = arg;
    CHECK(!pcr02_feed(stream->engine, stream->input+CUT, (TOTAL-CUT)*2));
    return NULL;
}

/* The previous fixed window suppressed the second word at 53760 samples
 * and below, even for an independent pair of slow K2 utterances. */
static void partitions(void) {
    static int16_t pair[125000];
    const int blocks[] = {640, 317, 160, 480, 1, 1281};
    for (int mode = 0; mode < 3; ++mode) {
        int start = mode == 2 ? 15360 : 12000 - 480*mode;
        int prefix = mode == 2 ? 65760 : 132000 - 105120;
        int length = prefix + 70000 - start;
        CHECK(length <= (int)(sizeof(pair)/sizeof(*pair)));
        memcpy(pair, mode == 2 ? pcm : pcm+105120, prefix*sizeof(*pcm));
        memcpy(pair+prefix, pcm+start, (70000-start)*sizeof(*pcm));
        const Expected expected[] = {{mode == 2 ? 64560 : 25680, mode == 2 ? 2 : 1},
                                     {mode == 2 ? 114960 : 79440 + 480*mode, 2}};
        for (size_t j = 0; j < sizeof(blocks)/sizeof(*blocks); ++j) {
            Stream stream = {0};
            stream.engine = pcr02_open(record, &stream);
            CHECK(stream.engine);
            for (int i = 0; i < length; i += blocks[j]) {
                int n = length-i < blocks[j] ? length-i : blocks[j];
                CHECK(!pcr02_feed(stream.engine, pair+i, n*sizeof(*pair)));
                uint64_t end = i+n;
                unsigned due = (end >= expected[0].sample) + (end >= expected[1].sample);
                if (stream.count != due)
                    fprintf(stderr, "mode=%d block=%d samples=%d hits=%u expected=%u\n",
                            mode, blocks[j], i+n, stream.count, due);
                CHECK(stream.count == due);
            }
            pcr02_close(stream.engine);
            expect(&stream, 2, expected);
        }
    }
    puts("PASS adjacent K1/K2 and K2/K2 across six partitions");
}

int main(int argc, char **argv) {
    CHECK(argc == 2);
    FILE *file = fopen(argv[1], "rb");
    CHECK(file && fread(pcm, sizeof(*pcm), TOTAL, file) == TOTAL);
    CHECK(fgetc(file) == EOF && !ferror(file) && !fclose(file));
    partitions();
    const Expected all[] = {{64560,2}, {99600,2}, {130800,1}, {201360,2}};
    const Expected tail[] = {{35760,2}, {66480,1}, {137520,2}};
    for (int mode = 0; mode < 4; ++mode) {
        Stream a = {.input = pcm}, b = {.input = mode == 3 ? silence : pcm};
        a.engine = pcr02_open(record, &a);
        b.engine = pcr02_open(record, &b);
        CHECK(a.engine && b.engine);
        for (int i = 0; i < CUT; i += 640) {
            CHECK(!pcr02_feed(a.engine, a.input+i, 1280));
            CHECK(!pcr02_feed(b.engine, b.input+i, 1280));
        }
        CHECK(!a.count && !b.count);
        if (mode == 0) pcr02_reset(b.engine);
        if (mode == 1) CHECK(pcr02_feed(b.engine, pcm, 1) < 0);
        if (mode == 2) {
            CHECK(pcr02_set_floors(b.engine, 1, 0) < 0);
            CHECK(!pcr02_set_floors(b.engine, 0, 0));
        }
        if (mode == 0) {
            finish(&b);
            pcr02_close(b.engine);
            finish(&a);
        } else {
            pthread_t worker;
            CHECK(!pthread_create(&worker, NULL, finish, &a));
            finish(&b);
            CHECK(!pthread_join(worker, NULL));
            pcr02_close(b.engine);
        }
        pcr02_close(a.engine);
        expect(&a, 4, all);
        expect(&b, mode == 3 ? 0 : 3, tail);
    }
    puts("PASS reset odd-byte floors silence");
    return 0;
}

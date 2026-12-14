#include "r1_level.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d\n", __LINE__); return 1; } } while (0)

static unsigned char input[64001], output[64001], chunked[64001];
int main(void) {
    r1_level a = {0}, b = {0};
    CHECK(sizeof(a) == 16);
    for (unsigned i = 0; i < 32000; ++i) {
        unsigned value = 0;
        if (i < 3200 || i >= 24000) value = (i & 1) ? 65536u - 1024u : 1024u;
        else if (i == 3200) value = 32768u;
        else if (i == 3201) value = 32767u;
        input[2*i+1] = (unsigned char)value;
        input[2*i+2] = (unsigned char)(value >> 8);
    }
    r1_level_apply(&a, output+1, input+1, 64000);
    for (size_t start = 0; start < 64000;) {
        size_t bytes = 2 * (1 + start % 511);
        if (bytes > 64000 - start) bytes = 64000 - start;
        r1_level_apply(&b, chunked+1+start, input+1+start, bytes);
        start += bytes;
    }
    CHECK(memcmp(output, chunked, sizeof(output)) == 0);
    CHECK(memcmp(input+1, output+1, 320) == 0);
    CHECK(output[6398] == 16 && output[6400] == 240);
    CHECK(memcmp(input+6401, output+6401, 4) == 0);
    CHECK(a.boost == 12288 && a.boost == b.boost);
    memset(input, 0, sizeof(input));
    r1_level_apply(&a, output, input, 64000);
    CHECK(!a.boost && !a.hold && !a.samples && !a.peak);
    CHECK(memcmp(input, output, 64000) == 0);

    for (unsigned i = 0; i < 65536; ++i) {
        unsigned char pcm[] = {(unsigned char)i, (unsigned char)(i >> 8)};
        r1_level s = {.boost = 12288};
        r1_level_apply(&s, output, pcm, 2);
        unsigned y = (unsigned)output[0] | ((unsigned)output[1] << 8);
        CHECK((y < 32768u) == (i < 32768u));
        unsigned xmag = i < 32768u ? i : 65536u - i;
        unsigned ymag = y < 32768u ? y : 65536u - y;
        CHECK(ymag >= xmag && ymag <= 4u * xmag);
        CHECK(ymag <= 24576u || ymag == xmag);
    }
    return 0;
}

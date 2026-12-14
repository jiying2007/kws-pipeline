/* Standalone R4 research runner. One IPU client, one channel, no application hooks. */
#define _POSIX_C_SOURCE 200809L
#include "ipu_client.h"

/* Input records are flags (bit 0 resets the stream) and two NHWC feature frames.
 * Pacing uses absolute deadlines. Abort if more than four periods behind. */
static int replay(MI_IPU_CHN ch, FILE *src, FILE *dst, uint32_t blocks) {
    uint64_t origin = nanos(CLOCK_MONOTONIC);
    for (uint32_t i = 0; i < blocks; i++) {
        uint32_t reset;
        float features[FEATURES], scores[LOGITS];
        if (fread(&reset, sizeof reset, 1, src) != 1 || reset > 1 || (!i && !reset) ||
            fread(features, sizeof features, 1, src) != 1 || !valid(features, FEATURES)) return 1;
        uint64_t target = origin + 40000000ULL*i;
        struct timespec ts = {(time_t)(target/1000000000), (long)(target%1000000000)};
        int status;
        do status = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
        while (status == EINTR);
        if (!app_alive()) {
            fprintf(stderr, "application guard failed block=%u\n", i);
            return 1;
        }
        uint64_t start = nanos(CLOCK_MONOTONIC), cpu = nanos(CLOCK_PROCESS_CPUTIME_ID), elapsed;
        if (status || start > target + 160000000) {
            fprintf(stderr, "pacing failed block=%u status=%d late_us=%llu\n", i, status,
                    (unsigned long long)(start > target ? (start-target)/1000 : 0));
            return 1;
        }
        if (reset) memset(state, 0, sizeof state);
        if (invoke(ch, features, scores, &elapsed)) return 1;
        uint64_t now = nanos(CLOCK_MONOTONIC);
        uint64_t timing[] = {elapsed, now-start, now-target, nanos(CLOCK_PROCESS_CPUTIME_ID)-cpu};
        if (fwrite(timing, sizeof timing, 1, dst) != 1 || fwrite(scores, sizeof scores, 1, dst) != 1)
            return 1;
    }
    return !app_alive() || fgetc(src) != EOF || ferror(src) || fflush(dst);
}


int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) return 2;
    FILE *src = fopen(argv[2], "rb");
    if (!src) return 2;
    uint32_t header[2];
    if (fread(header, sizeof header, 1, src) != 1 || header[0] != 0x3443574b ||
        !header[1] || header[1] > MAX_BLOCKS || fseek(src, 0, SEEK_END) ||
        ftell(src) != (long)(sizeof header + header[1]*(4 + FEATURES*sizeof(float))) ||
        fseek(src, sizeof header, SEEK_SET)) {
        fclose(src);
        return 2;
    }
    if (argc == 5) {
        char path[48];
        const char *pid = argv[4];
        if (!*pid || strlen(pid) > 10 || strspn(pid, "0123456789") != strlen(pid)) {
            fclose(src);
            return 2;
        }
        snprintf(path, sizeof path, "/proc/%s/stat", pid);
        app_stat = open(path, O_RDONLY | O_CLOEXEC);
        if (app_stat < 0 || !app_alive()) {
            if (app_stat >= 0) close(app_stat);
            app_stat = -1;
            fclose(src);
            return 2;
        }
    }
    FILE *dst = fopen(argv[3], "wbx");
    if (!dst) {
        if (app_stat >= 0) close(app_stat);
        app_stat = -1;
        fclose(src);
        return 2;
    }
    int rc = run(argv[1], src, dst, header[1]);
    if (app_stat >= 0) close(app_stat);
    app_stat = -1;
    struct rusage usage;
    if (!getrusage(RUSAGE_SELF, &usage))
        fprintf(stderr, "blocks_requested=%u peak_rss_KiB=%ld\n", header[1], usage.ru_maxrss);
    if (fclose(dst)) rc = 1;
    if (fclose(src)) rc = 1;
    return rc;
}

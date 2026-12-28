#include "r1_sherpa_pcm.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>

static int print_event(void *user, const r1_sherpa_pcm_event *event)
{
    (void)user;
    printf("event %s %" PRIu64 " %" PRIu64 " %" PRIu64 " %d %d %.9f %.3f %.3f",
        event->tag, event->start_sample, event->end_sample, event->ready_sample,
        event->decision, event->score.used_beam, event->score.probability,
        event->decode_ms, event->review_ms);
    if (event->has_terminal)
        printf(" terminal=%.6f", event->terminal);
    putchar('\n');
    return ferror(stdout) != 0;
}

int main(int argc, char **argv)
{
    int pcm_gate = argc == 6 && !strcmp(argv[5], "--terminal-pcm");
    if (argc != 5 && !pcm_gate) {
        fprintf(stderr, "usage: %s encoder.onnx decoder.onnx joiner.onnx tokens.txt [--terminal-pcm] < input.pcm\n", argv[0]);
        return 2;
    }
    const SherpaOnnxKeywordSpotter *spotter = r1_sherpa_pcm_create_spotter(argv[1], argv[2], argv[3], argv[4]);
    r1_sherpa_pcm *pcm = r1_sherpa_pcm_create(spotter, pcm_gate, print_event, NULL);
    if (!pcm) {
        if (spotter)
            SherpaOnnxDestroyKeywordSpotter(spotter);
        return 3;
    }
    /* Deliberately split the file at a different boundary from the 160-sample
     * encoder ingress, just as a capture packet can span several blocks. */
    unsigned char bytes[3072];
    uint64_t received = 0;
    size_t count;
    int failed = 0;
    while ((count = fread(bytes, 1, sizeof bytes, stdin)) != 0) {
        r1_adla_capture_span span = {.first_sample = received, .end_sample = received + count / 2};
        if (r1_sherpa_pcm_push(pcm, &span, bytes, count)) {
            failed = 1;
            break;
        }
        received = span.end_sample;
    }
    if (!failed)
        failed = r1_sherpa_pcm_finish(pcm) != 0;
    r1_sherpa_pcm_stats stats = r1_sherpa_pcm_get_stats(pcm);
    struct rusage usage = {0};
    int measured = getrusage(RUSAGE_SELF, &usage) == 0;
    printf("complete %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %.3f %.3f %ld\n",
        received, stats.decoded, stats.candidates, stats.accepted,
        stats.decode_ms, stats.review_ms, measured ? usage.ru_maxrss : -1L);
    r1_sherpa_pcm_destroy(pcm);
    SherpaOnnxDestroyKeywordSpotter(spotter);
    return failed || ferror(stdin) || ferror(stdout) ? 4 : 0;
}

#pragma once
/* Include after the single-channel inference implementation. */
static int expired(uint64_t now, uint64_t due) {
    return !due || now < due || now - due > 160000000;
}

static int consume_events(observer *q, MI_IPU_CHN ch, FILE *dst,
        void (*hit)(void *, unsigned, unsigned, unsigned, unsigned), void *ctx) {
    r5_pcm pcm;
    obs_frame f;
    unsigned generation = 0;
    int reset = 1, rc;
    while ((rc = obs_receive(q, &f)) == 1) {
        obs_stamp s = f.stamp;
        if (!obs_current(q, f.generation)) continue;
        uint64_t start = nanos(CLOCK_MONOTONIC), ipu = 0;
        if (!app_alive() || expired(start, s.due_ns) ||
            s.offered_ns < s.due_ns || s.offered_ns > start) return 1;
        if (reset || generation != f.generation) {
            r5_reset(&pcm);
            memset(state, 0, sizeof state);
            generation = f.generation;
        }
        reset = s.eof;
        for (unsigned j = 0; j < f.count; j++) {
            int full = r5_push(&pcm, f.samples[j]);
            if (full < 0) return 1;
            if (!full && !(s.eof && j+1 == f.count && pcm.pending)) continue;
            if (!full) memset(pcm.block + 32, 0, 32*sizeof(float));
            float scores[LOGITS];
            uint64_t elapsed;
            if (invoke(ch, pcm.block, scores, &elapsed)) return 1;
            ipu += elapsed;
            for (unsigned i = 0; i < pcm.pending; i++) {
                unsigned end = 400 + pcm.decoder.frame*320;
#ifdef IFORD_HOST_VOTE
                unsigned id = host_vote(&pcm.decoder, scores, i);
#else
                unsigned id = r5_accept(&pcm.decoder, scores + 5*i);
#endif
                if (id && (!app_alive() || expired(nanos(CLOCK_MONOTONIC), s.due_ns)))
                    return 1;
                if (id && obs_current(q, generation)) {
                    if (hit) hit(ctx, s.stream, id, end, generation);
                    else if (dst) fprintf(dst, "E %u %u %u\n", s.stream, id, end);
                }
            }
            pcm.pending = 0;
        }
        uint64_t now = nanos(CLOCK_MONOTONIC);
        if (expired(now, s.due_ns)) return 1;
        if (!dst) continue;
        fprintf(dst, "Q7 %u %u %u %u %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                s.stream, s.end_sample, f.depth, pcm.decoder.frame,
                start-s.due_ns, now-s.due_ns, ipu, s.offered_ns-s.due_ns);
        if (ferror(dst)) return 1;
    }
    return rc != 0;
}

static inline int consume(observer *q, MI_IPU_CHN ch, FILE *dst) {
    return consume_events(q, ch, dst, NULL, NULL);
}

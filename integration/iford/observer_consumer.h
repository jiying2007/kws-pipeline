#pragma once
/* Include after the single-channel inference implementation. */
static int expired(uint64_t now, uint64_t due) {
    return !due || now < due || now - due > 160000000;
}

static int consume_error(FILE *trace, const char *stage, obs_stamp s,
                         uint64_t start, uint64_t ipu) {
    if (trace) {
        uint64_t now = nanos(CLOCK_MONOTONIC);
        fprintf(stderr, "consumer=%s stream=%u end=%u wait_ns=%" PRIu64
                " work_ns=%" PRIu64 " invoke_ns=%" PRIu64 "\n",
                stage, s.stream, s.end_sample, start >= s.due_ns ? start-s.due_ns : 0,
                now >= start ? now-start : 0, ipu);
    }
    return 1;
}

typedef struct {
    uint64_t count, cpu, work, worst, wait, busy, invoke, invoke_cpu, driver;
} obs_profile;

static int consume_loop(observer *q, MI_IPU_CHN ch, FILE *dst,
        void (*hit)(void *, unsigned, unsigned, unsigned, unsigned), void *ctx,
        obs_profile *profile) {
    r5_pcm pcm;
    obs_frame f;
    unsigned generation = 0;
    int reset = 1, rc;
    while ((rc = obs_receive(q, &f)) == 1) {
        obs_stamp s = f.stamp;
        if (!obs_current(q, f.generation)) continue;
        uint64_t start = nanos(CLOCK_MONOTONIC), ipu = 0;
        uint64_t cpu = profile ? nanos(CLOCK_THREAD_CPUTIME_ID) : 0;
        uint64_t invoke_wall = 0, invoke_cpu = 0;
        if (!app_alive()) return consume_error(dst, "app", s, start, ipu);
        if (expired(start, s.due_ns) || s.offered_ns < s.due_ns || s.offered_ns > start)
            return consume_error(dst, "dequeue", s, start, ipu);
        if (reset || generation != f.generation) {
            r5_reset(&pcm);
            memset(state, 0, sizeof state);
            generation = f.generation;
        }
        reset = s.eof;
        for (unsigned j = 0; j < f.count; j++) {
            int full = r5_push(&pcm, f.samples[j]);
            if (full < 0) return consume_error(dst, "pcm", s, start, ipu);
            if (!full && !(s.eof && j+1 == f.count && pcm.pending)) continue;
            if (!full) memset(pcm.block + 32, 0, 32*sizeof(float));
            float scores[LOGITS];
            uint64_t elapsed;
            uint64_t before = profile ? nanos(CLOCK_MONOTONIC) : 0;
            uint64_t busy = profile ? nanos(CLOCK_THREAD_CPUTIME_ID) : 0;
            if (invoke(ch, pcm.block, scores, &elapsed))
                return consume_error(dst, "invoke", s, start, ipu);
            if (profile) {
                invoke_cpu += nanos(CLOCK_THREAD_CPUTIME_ID) - busy;
                invoke_wall += nanos(CLOCK_MONOTONIC) - before;
            }
            ipu += elapsed;
            for (unsigned i = 0; i < pcm.pending; i++) {
                unsigned end = 400 + pcm.decoder.frame*320;
#ifdef IFORD_HOST_VOTE
                unsigned id = host_vote(&pcm.decoder, scores, i);
#else
                unsigned id = r5_accept(&pcm.decoder, scores + 5*i);
#endif
                if (id && (!app_alive() || expired(nanos(CLOCK_MONOTONIC), s.due_ns)))
                    return consume_error(dst, "callback_guard", s, start, ipu);
                if (id && obs_current(q, generation)) {
                    if (hit) hit(ctx, s.stream, id, end, generation);
                    else if (dst) fprintf(dst, "E %u %u %u\n", s.stream, id, end);
                }
            }
            pcm.pending = 0;
        }
        uint64_t now = nanos(CLOCK_MONOTONIC);
        if (profile) {
            uint64_t end_cpu = nanos(CLOCK_THREAD_CPUTIME_ID);
            if (!cpu || end_cpu < cpu || now < start || invoke_cpu > end_cpu - cpu)
                return consume_error(dst, "clock", s, start, ipu);
            profile->count++;
            profile->cpu += end_cpu - cpu;
            profile->work += now - start;
            if (now - s.due_ns > profile->worst) {
                profile->worst = now - s.due_ns;
                profile->wait = start - s.due_ns;
                profile->busy = end_cpu - cpu;
                profile->invoke = invoke_wall;
                profile->invoke_cpu = invoke_cpu;
                profile->driver = ipu;
            }
        }
        if (expired(now, s.due_ns)) return consume_error(dst, "deadline", s, start, ipu);
        if (!dst) continue;
        fprintf(dst, "Q7 %u %u %u %u %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                s.stream, s.end_sample, f.depth, pcm.decoder.frame,
                start-s.due_ns, now-s.due_ns, ipu, s.offered_ns-s.due_ns);
        if (ferror(dst)) return 1;
    }
    return rc != 0;
}

static int consume_events(observer *q, MI_IPU_CHN ch, FILE *dst,
        void (*hit)(void *, unsigned, unsigned, unsigned, unsigned), void *ctx) {
    /* SDK replay only. Keep other trace producers and untraced sessions unchanged. */
    obs_profile p = {0};
    int rc = consume_loop(q, ch, dst, hit, ctx, dst && hit ? &p : NULL);
    if (p.count)
        fprintf(stderr, "profile_ns n=%" PRIu64 " cpu=%" PRIu64 " work=%" PRIu64
                " worst=%" PRIu64 " wait=%" PRIu64 " busy=%" PRIu64
                " invoke=%" PRIu64 " invoke_cpu=%" PRIu64 " driver=%" PRIu64 "\n",
                p.count, p.cpu, p.work, p.worst, p.wait, p.busy,
                p.invoke, p.invoke_cpu, p.driver);
    return rc;
}

static inline int consume(observer *q, MI_IPU_CHN ch, FILE *dst) {
    return consume_events(q, ch, dst, NULL, NULL);
}

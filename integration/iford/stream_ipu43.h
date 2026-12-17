/* Fourth channel shares the existing IPU device, worker and shutdown lock. */
#pragma once
#include "incremental43.h"
static stream43 stream_state;
static MI_IPU_CHN stream_channel;
static int stream_active;
static unsigned stream_retry;
static unsigned stream_calls,stream_deferred;
static uint64_t stream_peak;
static float stream_best[2];
static uint64_t stream_last[2],stream_extra[2];
#ifdef IFORD_GATE44
static unsigned pressure_skips;
static int agreement44;
static unsigned agree44(const float seq[2], const float pairs[32][2], float *score) {
    float peak[2]={0};
    for (unsigned i=0;i<32;++i)
        for (unsigned k=0;k<2;++k) peak[k]=fmaxf(peak[k],pairs[i][k]);
    unsigned k=seq[1]>seq[0];
    /* Conservative when either hot threshold is raised above the evaluated preset. */
    if (limits[k]>(k?.70f:.50f) || limits[k+2]>(k?.50f:.60f)) return 0;
    if (k!=(unsigned)(peak[1]>peak[0]) || peak[k]<.25f || !(seq[k]>=.55f && seq[k]<=1.f))
        return 0;
    *score=seq[k];
    return k+1;
}
static int skip_opportunistic(unsigned mask, unsigned source, uint64_t age) {
    return mask==3 && source==H41_SCAN && age>60000000;
}

static void report44(const stream43 *s, uint64_t elapsed) {
#ifdef IFORD_GATE50
    if (s->soft[0]>=.25f || s->soft[1]>=.25f ||
        s->temporal[3].word[0]>=.50f || s->temporal[3].word[1]>=.50f) {
        char joint[144];
        int size=snprintf(joint,sizeof joint,
            "%lld [KWS] evidence50 block=%llu soft=%.4f,%.4f head=%.5f,%.5f\n",
            (long long)time(NULL),(unsigned long long)pending.blocks,
            s->soft[0],s->soft[1],s->temporal[3].word[0],s->temporal[3].word[1]);
        if (size>0 && (size_t)size<sizeof joint) log_line(joint,size);
    }
#endif
    /* One record at most per 300 ms. Keep the paired scores in the same chunk. */
    if (s->sequence[0]<.08f && s->sequence[1]<.08f &&
        s->joint[0]<.05f && s->joint[1]<.05f) return;
    char line[192];
    int n=snprintf(line,sizeof line,
        "%lld [KWS] evidence44 block=%llu seq=%.3f,%.3f word=%.3f,%.3f joint=%.3f,%.3f us=%llu\n",
        (long long)time(NULL),(unsigned long long)pending.blocks,
        s->sequence[0],s->sequence[1],s->word[0],s->word[1],s->joint[0],s->joint[1],
        (unsigned long long)(elapsed/1000));
    if (n>0 && (size_t)n<sizeof line) log_line(line,n);
#ifdef IFORD_GATE45
    float peak[2]={0};
    for (unsigned i=0;i<32;i++)
        for (unsigned k=0;k<2;k++) peak[k]=fmaxf(peak[k],word_state.pair44[i][k]);
    n=snprintf(line,sizeof line,
        "%lld [KWS] temporal45 block=%llu primary=%.3f,%.3f short=%.4f,%.4f continuous=%.4f,%.4f\n",
        (long long)time(NULL),(unsigned long long)pending.blocks,peak[0],peak[1],
        s->temporal[0].word[0],s->temporal[0].word[1],s->temporal[1].word[0],s->temporal[1].word[1]);
    if (n>0 && (size_t)n<sizeof line) log_line(line,n);
#endif
}
#endif
static float s43_floor(unsigned k) { return fmaxf(k ? .70f : .60f,limits[k+2]); }

static void s43_report(const char *reason) {
    char line[180];
    int n=snprintf(line,sizeof line,
        "%lld [KWS] stream43 %s channel=%d calls=%u deferred=%u peak_us=%llu joint=%.3f,%.3f\n",
        (long long)time(NULL),reason,(int)stream_channel,stream_calls,stream_deferred,
        (unsigned long long)(stream_peak/1000),stream_best[0],stream_best[1]);
    if (n>0 && (size_t)n<sizeof line) log_line(line,n);
}

static void s43_close(void) {
    if (stream_active) FAILED(MI_IPU_DestroyCHN(stream_channel));
    stream_active=0;
}

static int s43_invoke(stream43 *s, FILE *probe) {
    static MI_IPU_TensorVector_t in,out;
    float p[10][5];
    int failed=1;
    if (s->rows<10 || !valid(s->x[0],4000)) return -1;
    memset(&in,0,sizeof in);
    memset(&out,0,sizeof out);
    if (FAILED(MI_IPU_GetInputTensors(stream_channel,&in))) return -1;
    if (in.u32TensorCount!=5) goto release_in;
    for (unsigned i=0;i<5;i++) {
        void *buf=in.astArrayTensors[i].ptTensorData[0];
        size_t bytes=i ? sizeof s->state[0] : 10*sizeof s->x[0];
        if (!buf) goto release_in;
        memcpy(buf,i ? (void *)s->state[i-1] : (void *)s->x,bytes);
        if (FAILED(MI_SYS_FlushInvCache(buf,bytes))) goto release_in;
    }
    if (FAILED(MI_IPU_GetOutputTensors(stream_channel,&out))) goto release_in;
    if (out.u32TensorCount!=5 || FAILED(MI_IPU_Invoke(stream_channel,&in,&out))) goto release_out;
    for (unsigned i=0;i<5;i++) {
        const float *v=out.astArrayTensors[i].ptTensorData[0];
        if (!v || !valid(v,i ? 11*128 : 10*2601)) goto release_out;
        if (i) memcpy(s->state[i-1],v,sizeof s->state[0]);
    }
    s43_score(s,out.astArrayTensors[0].ptTensorData[0],p);
    failed=0;
release_out:
    failed|=FAILED(MI_IPU_PutOutputTensors(stream_channel,&out));
release_in:
    failed|=FAILED(MI_IPU_PutInputTensors(stream_channel,&in));
    if (failed || !valid(s->joint,2)) return -1;
    /* Only the hash-bound synthetic calibration fixture can reach this sink. */
    if (probe && (fwrite(s->x,sizeof s->x[0],10,probe)!=10 ||
                  fwrite(p,sizeof p,1,probe)!=1 ||
                  fwrite(s->word,sizeof s->word,1,probe)!=1 ||
                  fwrite(s->joint,sizeof s->joint,1,probe)!=1)) return -1;
#ifdef IFORD_GATE45
    if (probe) for (unsigned k=0;k<2;k++)
        if (fwrite(s->temporal[k].word,sizeof s->temporal[k].word,1,probe)!=1) return -1;
#endif
    s->rows-=10;
    memmove(s->x,s->x+10,s->rows*sizeof s->x[0]);
    ++s->chunks;
    return 0;
}

#ifndef IFORD_STREAM43_TEST
static int s43_probe(void) {
    static const char fixture[]="/tmp/kws43-synthetic.pcm";
    int fd=open(fixture,O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
    if (fd<0) return errno==ENOENT ? 0 : -1;
    struct stat st;
    int ok=!fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_uid==geteuid() &&
           st.st_nlink==1 && st.st_size==154560;
    unsigned char *raw=ok ? malloc(154560) : NULL;
    size_t used=0;
    while (raw && used<154560) {
        ssize_t m=read(fd,raw+used,154560-used);
        if (m<=0) break;
        used+=(size_t)m;
    }
    close(fd);
    if (used!=154560) { free(raw); return -1; }
    char hash[65];
    r1d_sha256_memory_hex(raw,used,hash);
    if (strcmp(hash,"c9b151587a49588e1533a87483a9eb2ca4e3ee283542ce33d10ba43c27c602b2")) {
        free(raw); return -1;
    }
#ifdef IFORD_GATE45
    fd=open("/tmp/kws45-reference.bin",O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
#elif defined(IFORD_GATE44)
    fd=open("/tmp/kws44-reference.bin",O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
#else
    fd=open("/tmp/kws43-reference.bin",O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
#endif
    if (fd<0) { free(raw); return errno==EEXIST ? 0 : -1; }
    FILE *f=fdopen(fd,"wb");
    if (!f) { close(fd); free(raw); return -1; }
    for (unsigned k=0;k<2 && ok;k++) {
        ok=!s43_init(&stream_state);
        for (unsigned i=0;i<77280 && ok;i+=1280) {
            unsigned bytes=77280-i<1280 ? 77280-i : 1280;
            ok=!s43_push(&stream_state,raw+k*77280+i,bytes);
            if (ok && stream_state.rows>=10) ok=!s43_invoke(&stream_state,f);
        }
        ok=ok && stream_state.chunks==8 && !stream_state.rows;
    }
    free(raw);
    return fclose(f) || !ok ? -1 : 0;
}
#endif

static void s43_open(void) {
    static char path[]="/customer/kws-ipu-1214/stream43.img";
    MI_IPUChnAttr_t attr={0};
    attr.u32InputBufDepth=attr.u32OutputBufDepth=1;
    stream_calls=stream_deferred=stream_retry=0;
#ifdef IFORD_GATE44
    pressure_skips=0;
#endif
    stream_peak=0;
    stream_best[0]=stream_best[1]=0;
    if (FAILED(__real_MI_IPU_CreateCHN(&stream_channel,&attr,NULL,path))) {
        s43_report("unavailable");
        return;
    }
    stream_active=1;
    if (FAILED(MI_IPU_GetInOutTensorDesc(stream_channel,&desc)) ||
        desc.u32InputTensorCount!=5 || desc.u32OutputTensorCount!=5 ||
        !tensor(desc.astMI_InputTensorDescs,10,400) ||
        !tensor(desc.astMI_OutputTensorDescs,10,2601)) goto bad;
    for (unsigned k=1;k<5;k++)
        if (!tensor(desc.astMI_InputTensorDescs+k,11,128) ||
            !tensor(desc.astMI_OutputTensorDescs+k,11,128)) goto bad;
#ifndef IFORD_STREAM43_TEST
    if (s43_probe()) goto bad;
#endif
    if (s43_init(&stream_state)) goto bad;
    s43_report("ready");
    return;
bad:
    s43_report("disabled");
    s43_close();
}

static unsigned s43_step(const void *data, uint64_t due, int busy, float *score) {
#ifdef IFORD_GATE44
    agreement44=0;
#endif
    if (!stream_active) return 0;
    stream43 *s=&stream_state;
    uint64_t start=nanos(CLOCK_MONOTONIC);
    if (s43_push(s,data,1280)) goto bad;
    if (s->rows<10) return 0;
    /* One block of slack, never discard a partial chunk on contention. */
    if (!stream_retry && (busy || start-due>40000000)) {
        stream_deferred++;
        stream_retry=1;
        return 0;
    }
    stream_retry=0;
    if (s43_invoke(s,NULL)) goto bad;
    uint64_t elapsed=nanos(CLOCK_MONOTONIC)-start;
#ifdef IFORD_GATE44
    report44(s,elapsed);
#endif
    if (elapsed>stream_peak) stream_peak=elapsed;
    for (unsigned k=0;k<2;k++) stream_best[k]=fmaxf(stream_best[k],s->joint[k]);
    if (!(++stream_calls%100)) {
        s43_report("running");
        stream_peak=0;
        stream_best[0]=stream_best[1]=0;
    }
    unsigned k=s->joint[1]>s->joint[0];
    *score=s->joint[k];
    if (*score>=s43_floor(k)) return k+1;
#ifdef IFORD_GATE44
    unsigned fallback=agree44(s->sequence,word_state.pair44,score);
    agreement44=fallback!=0;
    return fallback;
#else
    return 0;
#endif
bad:
    s43_report("error");
    s43_close();
    return 0;
}

/* Host fault injection using the locally installed IFORD headers. */
#ifdef SIL_VIRTUAL_TIME
/* Simulator time is unrelated to the ARM scheduler. Advance on absolute sleeps. */
#define _POSIX_C_SOURCE 200809L
#include <time.h>
static struct timespec virtual_time;
static int read_virtual(clockid_t id, struct timespec *ts) {
    *ts = virtual_time;
    return 0;
}
static int advance_virtual(clockid_t id, int flags, const struct timespec *ts, struct timespec *rem) {
    virtual_time = *ts;
    return 0;
}
#define clock_gettime read_virtual
#define clock_nanosleep advance_virtual
#endif
#define main replay_main
#include "../integration/iford/ctc_replay.c"
#undef main
#include <assert.h>
#include <stdlib.h>

static float feature[FEATURES], history[HISTORY], next[HISTORY], logits[LOGITS];
static int stage, fault, calls;
static void transition(int from, int to) { assert(stage == from); stage = to; }
MI_S32 MI_SYS_Init(MI_U16 id) { transition(0, 1); return 0; }
MI_S32 MI_SYS_Exit(MI_U16 id) { transition(1, 0); return 0; }
MI_S32 MI_SYS_FlushInvCache(void *p, MI_U32 n) { return fault == 6; }
MI_S32 MI_IPU_GetOfflineModeStaticInfo(SerializedReadFunc f, char *p, MI_IPU_OfflineModelStaticInfo_t *info) {
    info->u32VariableBufferSize = fault == 1 ? 1048577 : 1024;
    return 0;
}
MI_S32 MI_IPU_CreateDevice(MI_IPU_DevAttr_t *a, SerializedReadFunc f, char *s, MI_U32 n) {
    transition(1, 2);
    return 0;
}
MI_S32 MI_IPU_DestroyDevice(void) { transition(2, 1); return 0; }
MI_S32 MI_IPU_CreateCHN(MI_IPU_CHN *ch, MI_IPUChnAttr_t *a, SerializedReadFunc f, char *s) {
    if (fault == 2) return 1;
    *ch = 7;
    transition(2, 3);
    return 0;
}
MI_S32 MI_IPU_DestroyCHN(MI_IPU_CHN ch) { assert(ch == 7); transition(3, 2); return 0; }
static void port(MI_IPU_TensorDesc_t *t, int width, int depth) {
    t->u32TensorDim = 4;
    t->u32TensorShape[0] = t->u32TensorShape[1] = 1;
    t->u32TensorShape[2] = width;
    t->u32TensorShape[3] = depth;
    t->s32AlignedBufSize = width*depth*sizeof(float);
    t->eLayoutType = E_IPU_LAYOUT_TYPE_NHWC;
    t->eElmFormat = MI_IPU_FORMAT_FP32;
}
MI_S32 MI_IPU_GetInOutTensorDesc(MI_IPU_CHN ch, MI_IPU_SubNet_InputOutputDesc_t *d) {
    d->u32InputTensorCount = d->u32OutputTensorCount = 2;
    port(&d->astMI_InputTensorDescs[0], 2, fault == 3 ? 31 : 32);
    port(&d->astMI_InputTensorDescs[1], 254, 64);
    port(&d->astMI_OutputTensorDescs[0], 2, 5);
    port(&d->astMI_OutputTensorDescs[1], 254, 64);
    return 0;
}
MI_S32 MI_IPU_GetInputTensors(MI_IPU_CHN ch, MI_IPU_TensorVector_t *v) {
    if (fault == 4) return 1;
    transition(3, 4);
    v->u32TensorCount = 2;
    v->astArrayTensors[0].ptTensorData[0] = feature;
    v->astArrayTensors[1].ptTensorData[0] = history;
    return 0;
}
MI_S32 MI_IPU_GetOutputTensors(MI_IPU_CHN ch, MI_IPU_TensorVector_t *v) {
    if (fault == 5) return 1;
    transition(4, 5);
    v->u32TensorCount = 2;
    v->astArrayTensors[0].ptTensorData[0] = logits;
    v->astArrayTensors[1].ptTensorData[0] = next;
    return 0;
}
MI_S32 MI_IPU_PutOutputTensors(MI_IPU_CHN ch, MI_IPU_TensorVector_t *v) {
    transition(5, 4);
    return fault == 9;
}
MI_S32 MI_IPU_PutInputTensors(MI_IPU_CHN ch, MI_IPU_TensorVector_t *v) {
    transition(4, 3);
    return 0;
}
static int (*simulate)(float *, float *, float *, float *);
int host_replay(int (*callback)(float *, float *, float *, float *), char *src, char *dst) {
    char *argv[] = {"stub", "host-simulator", src, dst, NULL};
    assert(callback && stage == 0);
    simulate = callback;
    int rc = replay_main(4, argv);
    simulate = NULL;
    assert(stage == 0);
    return rc;
}
MI_S32 MI_IPU_Invoke(MI_IPU_CHN ch, MI_IPU_TensorVector_t *in, MI_IPU_TensorVector_t *out) {
    if (simulate) return simulate(feature, history, logits, next);
    assert(stage == 5 && history[0] == (calls == 1 ? 1 : 0));
    calls++;
    if (fault == 10) assert(ftruncate(app_stat, 0) == 0);
    next[0] = history[0]+1;
    logits[0] = fault == 8 ? NAN : 1;
    return fault == 7;
}
int main(void) {
    FILE *in = tmpfile(), *out = tmpfile();
    assert(in && out);
    for (int i = 0; i < 3; i++) {
        uint32_t reset = i != 1;
        assert(fwrite(&reset, 4, 1, in) && fwrite(feature, sizeof feature, 1, in));
    }
    for (fault = 0; fault <= 9; fault++) {
        calls = 0;
        rewind(in);
        rewind(out);
        int rc = run("stub", in, out, 3);
        assert(stage == 0 && !!rc == !!fault);
        if (!fault) assert(calls == 3 && ftell(out) == 216);
    }
    FILE *proc = tmpfile();
    assert(proc);
    app_stat = fileno(proc);
    assert(!app_alive());
    assert(fputs("790 (prog_pcr02) Z 1", proc) >= 0 && fflush(proc) == 0);
    assert(!app_alive());
    rewind(proc);
    assert(fputs("790 (prog_pcr02) S 1", proc) >= 0 && fflush(proc) == 0);
    assert(app_alive());
    calls = 0;
    fault = 10;
    rewind(in);
    rewind(out);
    assert(run("stub", in, out, 3) != 0);
    assert(stage == 0 && calls == 1 && ftell(out) == 72);
    app_stat = -1;
    fclose(proc);
    fclose(in);
    fclose(out);
    puts("IFORD stub: state carry/reset and 10 fault paths passed");
    return 0;
}

#ifndef IFORD_IPU_CLIENT_H
#define IFORD_IPU_CLIENT_H
#include "replay_clock.h"
#include "mi_sys.h"
#include "mi_ipu.h"

enum { FEATURES = 64, HISTORY = 254 * 64, LOGITS = 10, MAX_BLOCKS = 4096 };
static float state[HISTORY];
static int check(int result, const char *operation) {
    if (result) fprintf(stderr, "%s failed %#x\n", operation, (unsigned)result);
    return result != 0;
}
#define FAILED(op) check((op), #op)

static int tensor(const MI_IPU_TensorDesc_t *t, unsigned w, unsigned c) {
    fprintf(stderr, "tensor %.48s fmt=%d layout=%d dims=%u,%u,%u,%u stride=%u bytes=%u aligned=%d\n",
            t->name, t->eElmFormat, t->eLayoutType, t->u32TensorShape[0], t->u32TensorShape[1],
            t->u32TensorShape[2], t->u32TensorShape[3], t->u32InnerMostStride, t->u32BufSize,
            t->s32AlignedBufSize);
    return t->u32TensorDim == 4 && t->eElmFormat == MI_IPU_FORMAT_FP32 &&
           t->eLayoutType == E_IPU_LAYOUT_TYPE_NHWC && t->u32TensorShape[0] == 1 &&
           t->u32TensorShape[1] == 1 && t->u32TensorShape[2] == w && t->u32TensorShape[3] == c &&
           t->s32AlignedBufSize >= (int)(w*c*sizeof(float)) &&
           (!t->u32InnerMostStride || t->u32InnerMostStride == c*sizeof(float));
}

static int valid(const float *v, size_t count) {
    for (size_t i = 0; i < count; i++) if (!isfinite(v[i])) return 0;
    return 1;
}

static int invoke(MI_IPU_CHN ch, const float *features, float *scores, uint64_t *duration) {
    MI_IPU_TensorVector_t in = {0}, out = {0};
    int failed = 1;
    if (FAILED(MI_IPU_GetInputTensors(ch, &in))) return 1;
    if (FAILED(MI_IPU_GetOutputTensors(ch, &out))) goto release_in;
    if (in.u32TensorCount != 2 || out.u32TensorCount != 2) goto release_out;
    for (unsigned i = 0; i < 2; i++) {
        void *p = in.astArrayTensors[i].ptTensorData[0];
        size_t n = i ? sizeof(state) : FEATURES*sizeof(float);
        if (!p || !out.astArrayTensors[i].ptTensorData[0]) goto release_out;
        memcpy(p, i ? state : features, n);
        if (FAILED(MI_SYS_FlushInvCache(p, n))) goto release_out;
    }
    uint64_t start = nanos(CLOCK_MONOTONIC);
    if (FAILED(MI_IPU_Invoke(ch, &in, &out))) goto release_out;
    *duration = nanos(CLOCK_MONOTONIC) - start;
    memcpy(scores, out.astArrayTensors[0].ptTensorData[0], LOGITS*sizeof(float));
    memcpy(state, out.astArrayTensors[1].ptTensorData[0], sizeof(state));
    failed = !valid(scores, LOGITS) || !valid(state, HISTORY);
release_out:
    failed |= FAILED(MI_IPU_PutOutputTensors(ch, &out));
release_in:
    failed |= FAILED(MI_IPU_PutInputTensors(ch, &in));
    return failed;
}

static int replay(MI_IPU_CHN ch, FILE *src, FILE *dst, uint32_t blocks);
static int run(char *model, FILE *src, FILE *dst, uint32_t blocks) {
    MI_IPU_OfflineModelStaticInfo_t info = {0};
    MI_IPU_DevAttr_t dev = {0};
    MI_IPUChnAttr_t attr = {0};
    MI_IPU_CHN ch;
    static MI_IPU_SubNet_InputOutputDesc_t desc;
    int rc = 1;
    if (FAILED(MI_SYS_Init(0))) return 1;
    if (FAILED(MI_IPU_GetOfflineModeStaticInfo(NULL, model, &info))) goto sys_exit;
    fprintf(stderr, "model_bytes=%u variable_bytes=%u\n", info.u32OfflineModelSize, info.u32VariableBufferSize);
    if (info.u32VariableBufferSize > 1024*1024) goto sys_exit;
    dev.u32MaxVariableBufSize = info.u32VariableBufferSize;
    if (FAILED(MI_IPU_CreateDevice(&dev, NULL, NULL, 0))) goto sys_exit;
    attr.u32InputBufDepth = attr.u32OutputBufDepth = 1;
    if (FAILED(MI_IPU_CreateCHN(&ch, &attr, NULL, model))) goto device_exit;
    fprintf(stderr, "channel=%u\n", (unsigned)ch);
    if (FAILED(MI_IPU_GetInOutTensorDesc(ch, &desc))) goto channel_exit;
    if (desc.u32InputTensorCount != 2 || desc.u32OutputTensorCount != 2 ||
        !tensor(&desc.astMI_InputTensorDescs[0], 2, 32) ||
        !tensor(&desc.astMI_InputTensorDescs[1], 254, 64) ||
        !tensor(&desc.astMI_OutputTensorDescs[0], 2, 5) ||
        !tensor(&desc.astMI_OutputTensorDescs[1], 254, 64)) goto channel_exit;
    rc = replay(ch, src, dst, blocks);
channel_exit:
    rc |= FAILED(MI_IPU_DestroyCHN(ch));
device_exit:
    rc |= FAILED(MI_IPU_DestroyDevice());
sys_exit:
    rc |= FAILED(MI_SYS_Exit(0));
    return rc;
}
#endif

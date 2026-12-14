/* Standalone probe. Input must stop after the pending K1, before resolution. */
#include "fsmn_sdk.h"
#include <stdio.h>
#include "model.inc"
#include "frontend.inc"

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"failed line %d\n",__LINE__); return 1; } } while (0)
typedef struct {
    fsmn_sdk *sdk;
    unsigned calls;
    int fail, busy;
    fsmn_event last;
} observer;

static int callback(void *opaque, const fsmn_event *event) {
    observer *o = opaque;
    o->last = *event;
    ++o->calls;
    o->busy = fsmn_sdk_reset(o->sdk, 0);
    return o->fail;
}

int main(void) {
    static unsigned char pcm[320000];
    size_t n = fread(pcm, 1, sizeof(pcm), stdin);
    CHECK(n && n < sizeof(pcm) && !(n%2) && feof(stdin) && !ferror(stdin));
    observer o = {0};
    o.sdk = fsmn_sdk_create_view(model_data, sizeof(model_data), frontend_data,
                                sizeof(frontend_data), 0, callback, NULL, &o);
    CHECK(o.sdk);
    for (unsigned mode=0; mode<5; ++mode) {
        uint64_t origin = 123 + mode;
        CHECK(fsmn_sdk_reset(o.sdk, origin)==FSMN_OK);
        o.calls=0;
        o.fail=mode==3;
        for (size_t at=0; at<n;) {
            size_t used=0, chunk=mode==4 ? 1279 : 1280;
            if (chunk>n-at) chunk=n-at;
            CHECK(fsmn_sdk_feed(o.sdk, pcm+at, chunk, &used)==FSMN_OK && used==chunk);
            at+=used;
        }
        CHECK(!o.calls && !fsmn_sdk_event_count(o.sdk));
        if (mode==1 || mode==2) {
            if (mode==1) CHECK(fsmn_sdk_reset(o.sdk,0)==FSMN_OK);
            else CHECK(fsmn_sdk_notify_gap(o.sdk,origin+n/2+1)==FSMN_OK);
            CHECK(fsmn_sdk_finish(o.sdk)==FSMN_OK && !o.calls && !fsmn_sdk_event_count(o.sdk));
        } else {
            CHECK(fsmn_sdk_finish(o.sdk)==(o.fail ? FSMN_CALLBACK_ERROR : FSMN_OK));
            CHECK(o.calls==1 && fsmn_sdk_event_count(o.sdk)==1 && o.busy==FSMN_BAD_STATE);
            CHECK(o.last.keyword_id==1 && o.last.delivery_end_sample==origin+n/2);
            CHECK(o.last.dependency_end_sample==origin+720+480*o.last.model_frame);
            CHECK(o.last.dependency_end_sample<=o.last.delivery_end_sample);
        }
        CHECK(fsmn_sdk_finish(o.sdk)==FSMN_BAD_STATE);
    }
    CHECK(fsmn_sdk_destroy(o.sdk)==FSMN_OK);
    printf("pending lifecycle ok state_bytes=%zu\n", fsmn_sdk_state_bytes());
    return 0;
}

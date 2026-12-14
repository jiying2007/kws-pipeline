/* Noncommercial R1 research replay. No calibrated decision score. */
#ifdef PCR02_R1_VIEW
#define _GNU_SOURCE
#include <fcntl.h>
#include <link.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include "pcr02_wake.h"
#include "fsmn_sdk.h"
#include <stdlib.h>
#include "model.inc"
#include "frontend.inc"
#ifdef PCR02_R1_LEVEL
#include "r1_level.h"
#endif
#ifdef PCR02_R1_TRACE
#include <stdio.h>
#endif

struct pcr02_wake {
#ifdef PCR02_R1_LEVEL
    r1_level level;
#endif
    fsmn_sdk *sdk;
    pcr02_sink sink;
    void *user;
    int blocked;
#ifdef PCR02_R1_VIEW
    void *mapping;
    size_t mapping_size;
#endif
};

#ifdef PCR02_R1_VIEW
/* Only a statically linked adapter in the main Linux executable is supported.
 * Locate its bytes without reading through a typed pointer to a C byte array.
 * The SDK authenticates the fresh file mapping before using its typed view. */
static int locate_model(struct dl_phdr_info *info, size_t size, void *arg) {
    (void)size;
    if (info->dlpi_name && info->dlpi_name[0]) return 0;
    uintptr_t address = (uintptr_t)model_data;
    for (size_t i = 0; i < info->dlpi_phnum; ++i) {
        const ElfW(Phdr) *p = &info->dlpi_phdr[i];
        if (p->p_type != PT_LOAD || (p->p_flags & PF_W)) continue;
        uintptr_t start = info->dlpi_addr + p->p_vaddr;
        if (address >= start && p->p_filesz >= sizeof(model_data) &&
            address - start <= p->p_filesz - sizeof(model_data)) {
            *(uint64_t *)arg = (uint64_t)p->p_offset + (address - start);
            return 1;
        }
    }
    return 0;
}

static const unsigned char *map_model(pcr02_wake *w) {
    uint64_t offset = 0;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || dl_iterate_phdr(locate_model, &offset) != 1) return NULL;
    int fd = open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) || st.st_size < 0 || offset > (uint64_t)st.st_size ||
        sizeof(model_data) > (uint64_t)st.st_size - offset) {
        close(fd);
        return NULL;
    }
    size_t prefix = (size_t)(offset % (uint64_t)page);
    w->mapping_size = prefix + sizeof(model_data);
    w->mapping = mmap(NULL, w->mapping_size, PROT_READ, MAP_PRIVATE, fd, (off_t)(offset - prefix));
    close(fd);
    if (w->mapping == MAP_FAILED) return NULL;
    return (const unsigned char *)w->mapping + prefix;
}
#endif

static int proposal(void *opaque, const fsmn_event *e) {
    pcr02_wake *w = opaque;
    if (e->abi != FSMN_SDK_ABI || e->keyword_id < 1 || e->keyword_id > 2) return -1;
#ifdef PCR02_R1_TRACE
    fprintf(stderr, "R1_BOUNDS %u %llu %llu\n", (unsigned)e->keyword_id,
            (unsigned long long)e->first_token_frame, (unsigned long long)e->model_frame);
#endif
    const pcr02_hit hit = {e->keyword_id, 2u - e->keyword_id,
        e->keyword_id == 1 ? "你好小窝" : "小窝小窝", -1.f, e->dependency_end_sample};
    w->sink(w->user, &hit);
    return 0;
}

pcr02_wake *pcr02_open(pcr02_sink sink, void *user) {
    if (!sink) return NULL;
    pcr02_wake *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->sink = sink;
    w->user = user;
#ifdef PCR02_R1_VIEW
    const unsigned char *view = map_model(w);
    if (!view) { free(w); return NULL; }
    w->sdk = fsmn_sdk_create_view(view, sizeof(model_data), frontend_data,
                                  sizeof(frontend_data), 0, proposal, NULL, w);
#else
    w->sdk = fsmn_sdk_create(model_data, sizeof(model_data), frontend_data,
                             sizeof(frontend_data), 0, proposal, NULL, w);
#endif
    if (!w->sdk) {
#ifdef PCR02_R1_VIEW
        munmap(w->mapping, w->mapping_size);
#endif
        free(w);
        return NULL;
    }
    return w;
}

void pcr02_close(pcr02_wake *w) {
    if (w) {
        fsmn_sdk_destroy(w->sdk);
#ifdef PCR02_R1_VIEW
        munmap(w->mapping, w->mapping_size);
#endif
        free(w);
    }
}

void pcr02_reset(pcr02_wake *w) {
#ifdef PCR02_R1_LEVEL
    if (w) w->level = (r1_level){0};
#endif
    if (w) (void)fsmn_sdk_reset(w->sdk, 0);
}

int pcr02_set_floors(pcr02_wake *w, float nihao, float repeat) {
    if (!w) return -1;
    w->blocked = nihao != 0.f || repeat != 0.f;
    if (w->blocked) pcr02_reset(w);
    return w->blocked ? -1 : 0;
}

int pcr02_feed(pcr02_wake *w, const void *pcm, size_t bytes) {
    const unsigned char *p = pcm;
    if (!w || w->blocked || !p || !bytes || bytes % 2) goto fail;
    while (bytes) {
        size_t used = 0;
        size_t n = bytes > FSMN_MAX_INPUT_BYTES ? FSMN_MAX_INPUT_BYTES : bytes;
        const unsigned char *input = p;
#ifdef PCR02_R1_LEVEL
        unsigned char adjusted[1280];
        if (n > sizeof(adjusted)) n = sizeof(adjusted);
        r1_level_apply(&w->level, adjusted, p, n);
        input = adjusted;
#endif
        if (fsmn_sdk_feed(w->sdk, input, n, &used) != FSMN_OK || used != n) goto fail;
        bytes -= n;
        p += n;
    }
    return 0;
fail:
    pcr02_reset(w);
    return -1;
}

#ifdef PCR02_PENDING_REPLAY
int pcr02_finish_replay(pcr02_wake *w) {
    return w && fsmn_sdk_finish(w->sdk) == FSMN_OK ? 0 : -1;
}
#endif

#ifdef PCR02_EVENT_DIGEST
const char *pcr02_model_sha256(void) { return PCR02_EVENT_DIGEST; }
#else
const char *pcr02_model_sha256(void) { return model_sha; }
#endif
const char *pcr02_pack_sha256(void) { return frontend_sha; }

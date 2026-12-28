"""Adapt the pinned R1 WAV/PCM tools to the instance-owned ADLA SDK."""

import argparse
import hashlib
from pathlib import Path


SOURCE_PINS = {
    "fsmn_run_view": "78545d421e732c4af7659cba0faa23bd7a275bc21438d6e973a73203eaee2f81",
    "fsmn_trace_view": "319b7f2d09f29714ec98d479739026f86450c30fc9e34d02454f8e0f3a0652be",
}

PROFILE_REPORT = """static int report_profile(r1_adla_stream *stream) {
    const char *path = getenv("R1_ADLA_PROFILE_DIR");
    if (!path || !*path) return 0;
    uint64_t hardware = 0, software = 0;
    if (r1_adla_get_last_profile(stream, &hardware, &software)) return 1;
    return fprintf(stderr, "{\\"last_frame_hardware_us\\":%" PRIu64
        ",\\"last_frame_software_us\\":%" PRIu64 "}\\n", hardware, software) < 0;
}
"""

FORWARD_TERMINAL_OPTION = r'''static int terminal_pcm_mode(void) {
    const char *value = getenv("R1_ADLA_FORWARD_TERMINAL_PCM");
    if (value && !strcmp(value, "cache")) return 2;
    return value && !strcmp(value, "1");
}

static int enable_forward_terminal(r1_adla_stream *stream) {
    int mode = terminal_pcm_mode();
    if (!mode) return 0;
#if defined(R1_ADLA_RESEARCH_TERMINAL_PCM) && defined(R1_ADLA_RESEARCH_K1_FORWARD)
    int rc = mode == 2 ? r1_adla_enable_forward_terminal_cache(stream) :
                         r1_adla_enable_forward_terminal_pcm(stream);
    if (rc == FSMN_OK) return 0;
#else
    (void)stream;
#endif
    fputs("Forward terminal PCM review unavailable in this stream\n", stderr);
    return 1;
}

static int report_forward_terminal(r1_adla_stream *stream) {
#if defined(R1_ADLA_RESEARCH_TERMINAL_PCM) && defined(R1_ADLA_RESEARCH_K1_FORWARD)
    if (!terminal_pcm_mode()) return 0;
    r1_adla_terminal_pcm_stats stats;
    if (r1_adla_get_forward_terminal_pcm_stats(stream, &stats)) return 1;
    return fprintf(stderr, "{\"type\":\"forward_terminal_pcm\",\"proposed\":%" PRIu64
        ",\"submitted\":%" PRIu64 ",\"confirmed\":%" PRIu64 ",\"ready\":%" PRIu64
        ",\"vetoed\":%" PRIu64 ",\"job_segment\":%" PRIu64 ",\"job_frame\":%" PRIu64
        ",\"submitted_ns\":%" PRIu64 ",\"started_ns\":%" PRIu64 ",\"finished_ns\":%" PRIu64
        ",\"confirm_segment\":%" PRIu64 ",\"confirm_frame\":%" PRIu64 ",\"confirm_ns\":%" PRIu64
        ",\"cache_frames\":%" PRIu64 ",\"cache_prepare_ns\":%" PRIu64
        ",\"cache_prepare_max_ns\":%" PRIu64 "}\n",
        stats.proposed, stats.submitted, stats.confirmed, stats.ready, stats.vetoed,
        stats.job_segment, stats.job_frame, stats.submitted_ns, stats.started_ns, stats.finished_ns,
        stats.confirm_segment, stats.confirm_frame, stats.confirm_ns, stats.cache_frames,
        stats.cache_prepare_ns, stats.cache_prepare_max_ns) < 0;
#else
    (void)stream;
    return 0;
#endif
}
'''

STREAM_POLICY = """#if defined(R1_ADLA_RESEARCH_K1_FORWARD)
#define R1_STREAM_POLICY "r1-bounded-word-path-k1-forward-research-v5"
#elif defined(R1_ADLA_RESEARCH_K2_SOFT_PATH) && defined(R1_ADLA_RESEARCH_K2_REPEAT_PENDING)
#define R1_STREAM_POLICY "r1-bounded-word-path-k2-soft-repeat-research-v4"
#elif defined(R1_ADLA_RESEARCH_K2_SOFT_PATH)
#define R1_STREAM_POLICY "r1-bounded-word-path-k2-soft-research-v4"
#elif defined(R1_ADLA_RESEARCH_K2_REPEAT_PENDING)
#define R1_STREAM_POLICY "r1-bounded-word-path-k2-pending-research-v3"
#elif defined(R1_ADLA_RESEARCH_WORD_PATH)
#define R1_STREAM_POLICY "r1-bounded-word-path-confirmation-research-v3"
#elif defined(R1_ADLA_RESEARCH_WO_MARGIN)
#define R1_STREAM_POLICY "r1-greedy-wo-margin3-research-v1"
#elif defined(R1_ADLA_RESEARCH_K2_RECOVERY)
#define R1_STREAM_POLICY "r1-k2-first-wo-recovery-research-v1"
#elif defined(R1_ADLA_RESEARCH_PHRASE_POLICY)
#define R1_STREAM_POLICY "r1-terminal-wo-k2-recovery-research-v1"
#else
#define R1_STREAM_POLICY "r1-greedy-complete-bounded-v1"
#endif
#if defined(R1_ADLA_RESEARCH_K1_GREETING_GAP)
#define R1_K1_GAP_POLICY "+k1-greeting-gap"
#else
#define R1_K1_GAP_POLICY ""
#endif
#if defined(R1_ADLA_RESEARCH_K2_REPETITION_GAP)
#define R1_K2_GAP_POLICY "+k2-repetition-gap"
#else
#define R1_K2_GAP_POLICY ""
#endif
#if defined(R1_ADLA_RESEARCH_K2_WEAK_LONG_JOIN)
#define R1_K2_WEAK_LONG_JOIN_POLICY "+k2-weak-long-join"
#else
#define R1_K2_WEAK_LONG_JOIN_POLICY ""
#endif
#if defined(R1_ADLA_RESEARCH_BU_VETO)
#define R1_BU_VETO_POLICY "+bu-veto"
#else
#define R1_BU_VETO_POLICY ""
#endif
#if defined(R1_ADLA_RESEARCH_K1_WEAK_HAO)
#define R1_K1_WEAK_HAO_POLICY "+k1-weak-hao"
#else
#define R1_K1_WEAK_HAO_POLICY ""
#endif
"""


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"Unexpected upstream CLI source for {old!r}")
    return source.replace(old, new)


def adapt(mode: str, source: str) -> str:
    source = replace_once(source, '#include "fsmn_sdk.h"', '#include "r1_adla_stream.h"')
    source = replace_once(source, "int main(", PROFILE_REPORT + "int main(")
    if mode == "stream":
        source = replace_once(source, "int main(", FORWARD_TERMINAL_OPTION + "\nint main(")
        source = replace_once(source, "r1-greedy-complete-bounded-v1",
                              '" R1_STREAM_POLICY R1_K1_GAP_POLICY R1_K2_GAP_POLICY R1_BU_VETO_POLICY'
                              ' R1_K1_WEAK_HAO_POLICY R1_K2_WEAK_LONG_JOIN_POLICY "')
        source = replace_once(source, '#include "r1_adla_stream.h"',
                              '#include "r1_adla_stream.h"\n\n' + STREAM_POLICY)
        source = replace_once(source, "#include <limits.h>", "#include <limits.h>\n#include <unistd.h>")
        source = replace_once(source, "MODEL.f32le FRONTEND.f32le", "MODEL.adla FRONTEND.f32le")
        source = replace_once(source,
            "unsigned char *w=read_exact(argv[2],FSMN_MODEL_BYTES),*t=read_exact(argv[3],FSMN_TABLE_BYTES);",
            "unsigned char *t=read_exact(argv[3],FSMN_TABLE_BYTES);")
        source = replace_once(source,
            "fsmn_sdk_create_view(w,w?FSMN_MODEL_BYTES:0,t,t?FSMN_TABLE_BYTES:0,0,event,NULL,NULL)",
            'r1_adla_create(argv[2],t,t?FSMN_TABLE_BYTES:0,0,event,NULL,NULL,getenv("R1_ADLA_PROFILE_DIR"))')
        source = replace_once(source,
            "    unsigned char buf[FSMN_MAX_INPUT_BYTES];",
            "    if (enable_forward_terminal(s)) {\n"
            "        r1_adla_destroy(s); if (input!=stdin) fclose(input); return 2;\n"
            "    }\n"
            "    unsigned char buf[FSMN_MAX_INPUT_BYTES];")
        source = replace_once(source,
            "uint64_t frames=fsmn_sdk_frame_count(s),events=fsmn_sdk_event_count(s);\n"
            "    size_t state_bytes=fsmn_sdk_state_bytes(),model_bytes=fsmn_sdk_weight_bytes();",
            "r1_adla_stats stats={0};\n"
            "    if (r1_adla_get_stats(s,&stats) || (!rc && stats.frames && report_profile(s)) ||\n"
            "        (!rc && report_forward_terminal(s))) rc=1;\n"
            "    uint64_t frames=stats.frames,events=stats.events;\n"
            "    size_t state_bytes=stats.state_bytes,model_bytes=stats.model_bytes;")
        source = replace_once(source,
            "size_t n=fread(buf,1,want,input);if (!n) {if (ferror(input) || wav) rc=1;break;}",
            """size_t n;
        if (input == stdin) {
            ssize_t got;
            do { got = read(STDIN_FILENO, buf, want); } while (got < 0 && errno == EINTR);
            if (got <= 0) { if (got < 0) rc = 1; break; }
            n = (size_t)got;
        } else {
            n = fread(buf, 1, want, input);
            if (!n) { if (ferror(input) || wav) rc = 1; break; }
        }""")
    else:
        source = replace_once(source, "trace_runner MODEL FRONTEND", "r1_adla_replay MODEL.adla FRONTEND")
        source = replace_once(source, "    unsigned char *w=read_exact(argv[1],FSMN_MODEL_BYTES);\n", "")
        source = replace_once(source, "if(!w || !t){free(w);free(t);", "if(!t){")
        source = replace_once(source,
            "fsmn_sdk_create_view(w,FSMN_MODEL_BYTES,t,FSMN_TABLE_BYTES,0,on_event,on_frame,NULL)",
            'r1_adla_create(argv[1],t,FSMN_TABLE_BYTES,0,on_event,on_frame,NULL,getenv("R1_ADLA_PROFILE_DIR"))')
        source = replace_once(source, "size_t weight_bytes=fsmn_sdk_weight_bytes();",
            "r1_adla_stats stats={0};\n"
            "    if (r1_adla_get_stats(sdk,&stats) || (!failure && stats.frames && report_profile(sdk))) failure=1;\n"
            "    size_t weight_bytes=stats.model_bytes;")
    source = source.replace("free(w);", "")
    for old, new in (("fsmn_sdk *", "r1_adla_stream *"), ("fsmn_sdk_feed", "r1_adla_feed"),
                     ("fsmn_sdk_finish", "r1_adla_finish"), ("fsmn_sdk_destroy", "r1_adla_destroy"),
                     ('\\"borrowed_immutable\\"', '\\"adla_owned_snapshot\\"'),
                     ('\\"decoded_weight_bytes\\"', '\\"adla_model_bytes\\"'),
                     ('\\"weights\\"', '\\"adla_model_bytes\\"'),
                     ('\\"physical_ssc305\\":false', '\\"backend\\":\\"adla_npu\\"'),
                     (',\\"owned_model_copy_bytes\\":0', '')):
        source = source.replace(old, new)
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for mode, name in (("stream", "fsmn_run_view"), ("replay", "fsmn_trace_view")):
        payload = (args.sdk / "src" / f"{name}.c").read_bytes()
        if hashlib.sha256(payload).hexdigest() != SOURCE_PINS[name]:
            raise ValueError(f"Unexpected upstream R1 CLI identity for {name}")
        (args.output / f"r1_adla_{mode}_main.c").write_text(adapt(mode, payload.decode()))


if __name__ == "__main__":
    main()

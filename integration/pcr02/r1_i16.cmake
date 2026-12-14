# Bind the event-only optimization to exact generated block4 sources. Do not
# modify the supplied SDK, the full-score observer, or the feature interface.
set(screen_dir "${root}/research/r1_stream_c/i16_certified_head")
function(read_pinned path sha output)
  file(SHA256 "${path}" actual)
  if(NOT actual STREQUAL sha)
    message(FATAL_ERROR "Unexpected block4 screen input: ${path}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  file(READ "${path}" contents)
  set(${output} "${contents}" PARENT_SCOPE)
endfunction()
read_pinned("${q}/core/r1dfsmn.c" c6a72f877374e8b1dcb6a0dd6ec3f651cb6c6c8d81ef1f1c6d8a2c3ed1dab3af network)
read_pinned("${q}/core/r1dfsmn.h" eb44cc0f6660e315ca5bc024a8975b40b7469aef83fd454139dea72016910b12 header)
read_pinned("${q}/core/r1d_stream.c" 30f72088dd24adf3b88fd0e08a59e02e346ef6f2a48c10573dc21a044ee96b8e stream)
read_pinned("${q}/src/fsmn_sdk.c" 6e8b71f87c3c60f30e7d9758c51a88fe5efc00c6c4ca31481985b6b2675b69b2 sdk)
if(PCR02_R1_VARIED_MODEL)
  # Both copy and view loaders verify the new FP32 source and package.
  read_pinned("${q}/core/model_identity.h" 2c565b425a88854d743518ebaf2065d50b29c33c55e9b762951f725f3831c4db identity)
  string(REPLACE "63f18045c64f95e0a57776a2860a2714fdf3fd8f21472d59fe865608030f3ed4"
    "${r1_model_digest}" identity "${identity}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/folded_identity.h" "${identity}")
  foreach(unit sdk stream)
    string(REPLACE "#include \"model_identity.h\"" "#include \"folded_identity.h\"" ${unit} "${${unit}}")
  endforeach()
  string(REPLACE "e9a3c3360bab0485b309eb2a3ef50869a8e917f50f28dbfd30673f57a88c86bb"
    "${r1_fp_digest}" network "${network}")
endif()
read_pinned("${screen_dir}/i16_certified_head.c" b1f4e610583fa9acab448be7ce10b2d812a5f498d6d290df89e5a888b6136209 screen)
read_pinned("${screen_dir}/i16_certified_head.h" 186daa3ea7adb1b7888141f43c409a8a8491c5f34170e2a8b73119e1a0c1f106 screen_header)

if(PCR02_R1_REUSE_BODY)
  string(REPLACE "double z[400], a[250], b[250], p[128], mem[128];" [=[/* The first 400->140 transform consumes z before b or p is
     * written. Each layer reads b[250], projects to p[128], copies the
     * memory output into the idle 140-vector and writes back to b.
     * The final 250->140 transform runs after the last memory read. */
    double z[400], a[140];
    double *const b = z, *const p = z + 250, *const mem = a;]=] network "${network}")
  string(FIND "${network}" "p = z + 250" reused)
  if(reused LESS 0)
    message(FATAL_ERROR "Unexpected FSMN activation template")
  endif()
endif()
string(REPLACE "r1dfsmn_status r1dfsmn_step(" "#include \"r1_screen.h\"\nr1dfsmn_status pcr02_step(r1_i16_head *screen, " network "${network}")
string(REPLACE "    affine_qhead(m, a, y);" [=[
    if (screen) {
        if (screen_output(screen, m, a, y)) goto fault;
    } else affine_qhead(m, a, y);]=] network "${network}")
if(PCR02_R1_BODY_F32)
  string(REPLACE "    affine(" "    if (r1_select_body(screen != NULL, " network "${network}")
  string(REGEX REPLACE "(if \\(r1_select_body\\([^;]+\\));" "\\1) goto fault;" network "${network}")
  string(REPLACE "#include \"r1_screen.h\"" "#include \"r1_screen.h\"\n#include \"r1_body_f32.h\"" network "${network}")
  string(REGEX MATCHALL "if \\(r1_select_body\\(" body_calls "${network}")
  list(LENGTH body_calls count)
  if(NOT count EQUAL 5)
    message(FATAL_ERROR "Expected five R1 float affine call sites")
  endif()
  add_executable(r1_f32_test r1_body4_test.c)
  target_compile_definitions(r1_f32_test PRIVATE PCR02_TEST_F32=1 PCR02_R1_AUDIT=1)
  target_compile_options(r1_f32_test PRIVATE -O2 -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off -fexcess-precision=standard)
  target_link_libraries(r1_f32_test PRIVATE m)
  if(PCR02_R1_F32_LANES)
    foreach(target fsmn_sdk_static r1_f32_test)
      target_compile_definitions(${target} PRIVATE PCR02_F32_LANES=1)
    endforeach()
  endif()
  if(PCR02_R1_NEON)
    target_compile_definitions(fsmn_sdk_static PRIVATE PCR02_F32_NEON=1)
    target_compile_definitions(r1_f32_test PRIVATE PCR02_F32_NEON=1)
    if(PCR02_R1_ZERO4)
      if(PCR02_R1_ZERO4_CHECK)
        target_compile_definitions(fsmn_sdk_static PRIVATE PCR02_F32_ZERO4_CHECK=1)
      endif()
      foreach(target fsmn_sdk_static r1_f32_test)
        target_compile_definitions(${target} PRIVATE PCR02_F32_ZERO4=1)
        if(PCR02_R1_ROWS8)
          target_compile_definitions(${target} PRIVATE PCR02_F32_ROWS8=1)
        endif()
      endforeach()
    endif()
    if(PCR02_R1_MLA)
      foreach(target fsmn_sdk_static r1_f32_test)
        target_compile_definitions(${target} PRIVATE PCR02_F32_MLA=1)
      endforeach()
    endif()
  endif()
  add_test(NAME r1_f32_contract COMMAND r1_f32_test)
elseif(PCR02_R1_BODY4)
  string(REPLACE "    affine(" "    if (r1_body4(" network "${network}")
  string(REGEX REPLACE "(if \\(r1_body4\\([^;]+\\));" "\\1) goto fault;" network "${network}")
  string(REPLACE "#include \"r1_screen.h\"" "#include \"r1_screen.h\"\n#include \"r1_body4.h\"" network "${network}")
  string(REGEX MATCHALL "if \\(r1_body4\\(" body_calls "${network}")
  list(LENGTH body_calls count)
  if(NOT count EQUAL 5)
    message(FATAL_ERROR "Expected five R1 affine call sites")
  endif()
  add_executable(r1_body4_test r1_body4_test.c)
  target_compile_options(r1_body4_test PRIVATE -O2 -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off -fexcess-precision=standard)
  target_link_libraries(r1_body4_test PRIVATE m)
  add_test(NAME r1_body4_contract COMMAND r1_body4_test)
  if(PCR02_R1_SPARSE)
    target_compile_definitions(r1_body4_test PRIVATE PCR02_R1_SPARSE=1)
    target_compile_definitions(fsmn_sdk_static PRIVATE PCR02_R1_SPARSE=1)
  endif()
endif()
string(APPEND network [=[
r1dfsmn_status r1dfsmn_step(r1dfsmn_model *m, const double *x, size_t nx,
                           double *y, size_t ny, double *t, size_t nt) {
    return pcr02_step(NULL,m,x,nx,y,ny,t,nt);
}
]=])
string(REPLACE "    r1dfsmn_model net;" "    r1dfsmn_model net;\n    r1_i16_head screen;" stream "${stream}")
string(REPLACE "r1dfsmn_step(&s->net,feature,400,s->logits" "pcr02_step(s->screen.quant_rows ? &s->screen : NULL,&s->net,feature,400,s->logits" stream "${stream}")
string(PREPEND stream [=[
#include "i16_certified_head.h"
#include "r1dfsmn.h"
r1dfsmn_status pcr02_step(r1_i16_head *, r1dfsmn_model *, const double *, size_t,
                           double *, size_t, double *, size_t);
]=])
if(PCR02_R1_COMPACT)
  include("${CMAKE_CURRENT_LIST_DIR}/r1_compact.cmake")
  set(packed "!s->frame_fn")
else()
set(packed "0")
string(APPEND stream [=[
int pcr02_enable_screen(r1d_stream *s) {
    return r1_i16_init(&s->screen, s->net.qhead, s->net.scales, s->net.biases);
}
]=])
string(PREPEND sdk "struct r1d_stream;\nint pcr02_enable_screen(struct r1d_stream *);\n")
string(REPLACE "    s->magic=SDK_MAGIC;" [=[
    if (!frame_fn && pcr02_enable_screen(s->core)) {
        r1d_destroy(s->core);
        free(s);
        return NULL;
    }
    s->magic=SDK_MAGIC;]=] sdk "${sdk}")
endif()
if(PCR02_R1_REPEAT_REPAIR OR PCR02_R1_COMPETITOR)
  string(REPLACE "#include \"fsmn_detector.h\"" "#include \"r1_repair.h\"" sdk "${sdk}")
  string(REPLACE "fsmn_detector detector;" "fsmn_detector detector; r1_history history;" sdk "${sdk}")
  string(REPLACE "fsmn_detector_init(&s->detector);" "r1_history_reset(&s->history, &s->detector);" sdk "${sdk}")
  string(REPLACE "fsmn_detector_step(&s->detector,frame,best)" "r1_repair_step(&s->history,&s->detector,frame,best,logits,${packed})" sdk "${sdk}")
  add_executable(r1_repair_test r1_repair_test.c)
  target_link_libraries(r1_repair_test PRIVATE fsmn_sdk_static)
  foreach(target r1_repair_test fsmn_sdk_static)
    target_compile_definitions(${target} PRIVATE
      R1_WU_GUARD=$<BOOL:${PCR02_R1_WU_GUARD}>
      R1_WEAK_TRANSITION=$<BOOL:${PCR02_R1_WEAK_TRANSITION}>
      R1_HAO_COMPETITOR=$<BOOL:${PCR02_R1_HAO_COMPETITOR}>
      R1_WU_PAIR=$<BOOL:${PCR02_R1_WU_PAIR}>
      R1_WU_MAX=$<BOOL:${PCR02_R1_WU_MAX}>
      R1_WU_NOON=$<BOOL:${PCR02_R1_WU_NOON}>
      R1_WU_MARGIN=$<BOOL:${PCR02_R1_WU_MARGIN}>
      R1_REPEAT_SIX=$<BOOL:${PCR02_R1_REPEAT_SIX}>
      R1_WEAK_REPEAT=$<BOOL:${PCR02_R1_WEAK_REPEAT}>
      R1_K2_CONTEXT=$<BOOL:${PCR02_R1_K2_CONTEXT}>
      R1_K2_ALT_CONTEXT=$<BOOL:${PCR02_R1_K2_ALT_CONTEXT}>
      R1_K2_SPLIT_ONSET=$<BOOL:${PCR02_R1_K2_SPLIT_ONSET}>
      R1_K2_REPEAT_RAPID=$<BOOL:${PCR02_R1_K2_REPEAT_RAPID}>
      R1_SPLIT_PAIR=$<BOOL:${PCR02_R1_SPLIT_PAIR}>
      R1_PAIR_GAP=$<BOOL:${PCR02_R1_PAIR_GAP}>
      R1_REPEAT_REPAIR=$<BOOL:${PCR02_R1_REPEAT_REPAIR}> R1_COMPETITOR=$<BOOL:${PCR02_R1_COMPETITOR}>)
  endforeach()
  add_test(NAME r1_repair_contract COMMAND r1_repair_test)
endif()
get_target_property(sources fsmn_sdk_static SOURCES)
list(REMOVE_ITEM sources core/r1dfsmn.c core/r1d_stream.c src/fsmn_sdk.c)
if(PCR02_R1_MEL)
  include(r1_mel.cmake)
endif()
if(PCR02_R1_K1_ORIGINAL)
  include(r1_original.cmake)
endif()
if(PCR02_R1_PARTIAL)
  string(PREPEND stream "#include \"r1_partial.h\"\n")
  string(REPLACE "    r1_mel_bank bank;" "    r1_mel_bank bank; r1_partial partial;" stream "${stream}")
  string(REPLACE "return r1_mel_frame(&((r1d_stream *)user)->bank,pcm,row,NULL);" [=[r1d_stream *s = user;
    if (s->screen.quant_rows) r1_partial_push(&s->partial,pcm);
    return r1_mel_frame(&s->bank,pcm,row,NULL);]=] stream "${stream}")
  string(REPLACE "s->original=0;" "memset(&s->partial,0,sizeof s->partial); s->original=0;" stream "${stream}")
  string(APPEND stream "\nint pcr02_partial(const r1d_stream *s){return r1_partial_repeat(&s->partial);}\n")
  string(PREPEND sdk "struct r1d_stream;\nint pcr02_partial(const struct r1d_stream *);\n")
  string(REPLACE "int keyword=r1_repair_step" "uint64_t previous_k2=s->detector.next_allowed[1];\n    int keyword=r1_repair_step" sdk "${sdk}")
  string(REPLACE "if (keyword) {" [=[if (keyword==2 && !s->frame_fn && pcr02_partial(s->core)) {
        s->detector.next_allowed[1]=previous_k2;
        return 0;
    }
    if (keyword) {]=] sdk "${sdk}")
  if(NOT stream MATCHES "r1_partial_push" OR NOT stream MATCHES "sizeof s->partial" OR
     NOT sdk MATCHES "pcr02_partial[(]s->core[)]")
    message(FATAL_ERROR "Unexpected partial repeat template")
  endif()
  add_executable(r1_partial_test r1_partial_test.c)
  if(PCR02_R1_ROLL_SIGNS)
    target_compile_definitions(fsmn_sdk_static PRIVATE PCR02_R1_ROLL_SIGNS)
    target_compile_definitions(r1_partial_test PRIVATE PCR02_R1_ROLL_SIGNS)
  endif()
  target_compile_options(r1_partial_test PRIVATE -Wall -Wextra -Werror)
  add_test(NAME r1_partial_contract COMMAND r1_partial_test)
endif()
if(PCR02_R1_SPARSE_SILENCE OR PCR02_R1_ZERO_MEL)
  target_compile_definitions(r1_mel_test PRIVATE PCR02_TEST_SPARSE_SILENCE=1)
  if(PCR02_R1_ZERO_MEL)
    target_compile_definitions(fsmn_sdk_static PRIVATE PCR02_R1_ZERO_MEL=1)
    target_compile_definitions(r1_mel_test PRIVATE PCR02_R1_ZERO_MEL=1)
  endif()
  string(REPLACE "return r1_mel_frame(&s->bank,pcm,row,NULL);"
    "if (s->screen.quant_rows && r1_silent_row(&s->bank,pcm,row)) return R1DCF_FBANK_OK;\n    return r1_mel_frame(&s->bank,pcm,row,NULL);"
    stream "${stream}")
  if(NOT stream MATCHES "r1_silent_row")
    message(FATAL_ERROR "Unexpected sparse silence template")
  endif()
endif()
if(PCR02_R1_QUANT_FLOOR OR PCR02_R1_SILENT_FLOOR)
  target_compile_definitions(r1_mel_test PRIVATE PCR02_TEST_QUANT_FLOOR=1)
  string(PREPEND stream "#include \"r1_quant_floor.h\"\n")
  string(REPLACE "r1_partial partial;" "r1_partial partial; double floor_log[80];" stream "${stream}")
  string(REPLACE "if(!rc)rc=r1_mel_init(&s->bank,tables,table_bytes);"
    "if(!rc)rc=r1_mel_init(&s->bank,tables,table_bytes);\n    if(!rc)r1_quant_init(&s->bank,s->floor_log);"
    stream "${stream}")
  if(PCR02_R1_SILENT_FLOOR)
    string(REPLACE "double floor_log[80];" "double floor_log[80]; unsigned zero_run;" stream "${stream}")
    string(REPLACE "memset(&s->partial,0,sizeof s->partial);" "s->zero_run=0; memset(&s->partial,0,sizeof s->partial);" stream "${stream}")
    string(REPLACE "r1_silent_row(&s->bank,pcm,row)" "r1_sustained_zero(&s->bank,pcm,row,s->floor_log,&s->zero_run)" stream "${stream}")
    if(NOT stream MATCHES "s->zero_run=0" OR NOT stream MATCHES "r1_sustained_zero")
      message(FATAL_ERROR "Unexpected sustained silence template")
    endif()
  else()
    string(REPLACE "return r1_mel_frame(&s->bank,pcm,row,NULL);" [=[int rc = r1_mel_frame(&s->bank,pcm,row,NULL);
    if (!rc && s->screen.quant_rows) r1_quant_apply(s->floor_log,row);
    return rc;]=] stream "${stream}")
  endif()
  string(REGEX MATCHALL "r1_quant_init" floors "${stream}")
  list(LENGTH floors floor_count)
  if(NOT floor_count EQUAL 2 OR (PCR02_R1_QUANT_FLOOR AND NOT stream MATCHES "r1_quant_apply"))
    message(FATAL_ERROR "Unexpected quantization floor template")
  endif()
endif()
if(PCR02_R1_PENDING)
  include(r1_pending.cmake)
endif()
foreach(unit network stream sdk)
  set(path "${CMAKE_CURRENT_BINARY_DIR}/pcr02_${unit}.c")
  file(WRITE "${path}" "/* Modified for PCR02 event-only screening. */\n${${unit}}\n")
  list(APPEND sources "${path}")
endforeach()
if(PCR02_R1_ONLINE_HEAD)
  # Private implementation generated only from the pinned research head.
  # Its public SDK wrapper remains opaque. Never mix private type layouts.
  set(screen_dir "${CMAKE_CURRENT_BINARY_DIR}/online")
  file(MAKE_DIRECTORY "${screen_dir}")
  if(PCR02_R1_DOT16)
    string(FIND "${screen}" "/* Exact integer dot product" dot_start)
    string(FIND "${screen}" "int r1_i16_init(" dot_end)
    if(dot_start LESS 0 OR dot_end LESS_EQUAL dot_start)
      message(FATAL_ERROR "Unexpected R1 integer dot template")
    endif()
    string(SUBSTRING "${screen}" 0 ${dot_start} dot_before)
    string(SUBSTRING "${screen}" ${dot_end} -1 dot_after)
    set(screen "${dot_before}#include \"r1_dot16.h\"\n${dot_after}")
    add_executable(r1_dot16_test r1_dot16_test.c)
    target_include_directories(r1_dot16_test PRIVATE "${screen_dir}")
    target_compile_options(r1_dot16_test PRIVATE -O2 -Wall -Wextra -Werror)
    if(PCR02_R1_NEON)
      target_compile_definitions(r1_dot16_test PRIVATE R1_I16_USE_NEON=1)
    endif()
    add_test(NAME r1_dot16_contract COMMAND r1_dot16_test)
  endif()
  string(REPLACE "    double candidate_upper[R1_I16_CLASSES]; /* reusable scratch, not output */" ""
         screen_header "${screen_header}")
  string(REPLACE "    double best_lower=-INFINITY;"
         "    double best=-INFINITY;uint32_t winner=UINT32_MAX;uint32_t exact=0u;"
         screen "${screen}")
  string(FIND "${screen}" "        double lower=nextafter" begin)
  string(FIND "${screen}" "        double v=exact_par4(h,id,hidden);" end)
  if(begin LESS 0 OR end LESS_EQUAL begin OR screen_header MATCHES "candidate_upper")
    message(FATAL_ERROR "Unexpected online classifier template")
  endif()
  string(SUBSTRING "${screen}" 0 ${begin} prefix)
  string(SUBSTRING "${screen}" ${end} -1 suffix)
  set(online_step [=[
        /* Ascending original IDs: equality cannot displace an earlier winner.
         * Keep the certified outward upper bound and exact par4 evaluator. */
        double upper=nextafter(approx+error,INFINITY);
        if(!isfinite(upper) || approx-error <= -DBL_MAX)
            return scan_all(h,hidden,result);
        if(upper<=best) continue;
]=])
  if(PCR02_R1_FAST_BOUND)
    string(REPLACE "error=nextafter(error,INFINITY);" "error=r1_error_up(error);" prefix "${prefix}")
    string(PREPEND prefix "#include \"r1_bound.h\"\n")
    set(online_step [=[
        double sum=approx+error;
        if(!isfinite(sum) || sum>=DBL_MAX || approx-error <= -DBL_MAX)
            return scan_all(h,hidden,result);
        if(r1_skip_row(sum,best)) continue;
]=])
    add_executable(r1_bound_test r1_bound_test.c)
    target_compile_options(r1_bound_test PRIVATE -Wall -Wextra -Werror -fno-fast-math)
    target_link_libraries(r1_bound_test PRIVATE m)
    add_test(NAME r1_bound_contract COMMAND r1_bound_test)
  endif()
  file(WRITE "${screen_dir}/i16_certified_head.h" "/* PCR02 online research layout */\n${screen_header}")
  file(WRITE "${screen_dir}/i16_certified_head.c" "/* PCR02 online research head */\n${prefix}${online_step}${suffix}")
  add_executable(r1_online_test r1_online_test.c)
  target_include_directories(r1_online_test PRIVATE "${screen_dir}")
  target_link_libraries(r1_online_test PRIVATE fsmn_sdk_static)
  target_compile_options(r1_online_test PRIVATE -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
  add_test(NAME r1_online_contract COMMAND r1_online_test)
endif()
list(APPEND sources "${screen_dir}/i16_certified_head.c")
set_property(TARGET fsmn_sdk_static PROPERTY SOURCES "${sources}")
if(PCR02_R1_REUSE_BODY)
  # Compile the pinned dense core under separate symbols for the test only.
  add_library(r1_body_reference OBJECT "${q}/core/r1dfsmn.c")
  foreach(symbol environment_ok load load_view reset copy_cache step)
    target_compile_definitions(r1_body_reference PRIVATE r1dfsmn_${symbol}=reference_${symbol})
  endforeach()
  target_compile_options(r1_body_reference PRIVATE -O2 -fno-fast-math -ffp-contract=off)
  add_executable(r1_reuse_test r1_reuse_test.c $<TARGET_OBJECTS:r1_body_reference>)
  target_include_directories(r1_reuse_test PRIVATE "${q}/core")
  target_compile_options(r1_reuse_test PRIVATE -Wall -Wextra -Werror)
  # Both dense steps consume the same verified package via the active loader.
  target_compile_definitions(r1_reuse_test PRIVATE PCR02_REUSE_SHA="${r1_model_digest}")
  target_link_libraries(r1_reuse_test PRIVATE fsmn_sdk_static)
  add_test(NAME r1_reuse_contract COMMAND r1_reuse_test "${r1_model_path}")
endif()
target_include_directories(fsmn_sdk_static PRIVATE "${screen_dir}" "${CMAKE_CURRENT_SOURCE_DIR}")
if(PCR02_R1_NEON)
  target_compile_definitions(fsmn_sdk_static PRIVATE R1_I16_USE_NEON=1)
endif()
if(PCR02_R1_AUDIT)
  target_compile_definitions(fsmn_sdk_static PRIVATE PCR02_R1_AUDIT=1)
endif()
option(PCR02_R1_PEAK_TRACE "Log screened competitors on host replay" OFF)
option(PCR02_R1_WO_FEATURES "Trace WO hidden states for offline host probes" OFF)
if(PCR02_R1_WO_FEATURES)
  if(NOT PCR02_R1_PEAK_TRACE)
    message(FATAL_ERROR "WO_FEATURES requires host PEAK_TRACE")
  endif()
  target_compile_definitions(fsmn_sdk_static PRIVATE PCR02_R1_WO_FEATURES=1)
endif()
if(PCR02_R1_PEAK_TRACE)
  if(CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "Peak traces are host diagnostics only")
  endif()
  target_compile_definitions(fsmn_sdk_static PRIVATE PCR02_R1_PEAK_TRACE=1)
endif()
if(NOT CMAKE_CROSSCOMPILING)
  add_executable(r1_observer_test r1_observer_test.c)
  target_include_directories(r1_observer_test PRIVATE "${q}/core")
  if(PCR02_R1_COMPACT AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_definitions(r1_observer_test PRIVATE R1_CHECK_ALLOC=1 R1_WU_PAIR=$<BOOL:${PCR02_R1_WU_PAIR}>)
    target_link_options(r1_observer_test PRIVATE -Wl,--wrap=calloc)
  endif()
  target_link_libraries(r1_observer_test PRIVATE fsmn_sdk_static)
  add_test(NAME r1_dense_observer COMMAND r1_observer_test
    "${r1_model_path}" "${q}/weights/frontend.f32le")
endif()

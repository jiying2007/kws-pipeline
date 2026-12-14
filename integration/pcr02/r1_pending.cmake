# Adapt only the pinned SDK translation unit. Keep its public event ABI.
string(REPLACE "#include \"r1_repair.h\"" "#include \"r1_repair.h\"\n#include \"r1_pending.h\"" sdk "${sdk}")
string(REPLACE "r1_history history;" "r1_history history; r1_pending pending;" sdk "${sdk}")
string(REPLACE "s->segment++;" "s->segment++; s->pending=(r1_pending){0};" sdk "${sdk}")
string(FIND "${sdk}" "    uint64_t previous_k2=" begin)
string(FIND "${sdk}" "        s->events++;" stop)
if(begin LESS 0 OR stop LESS_EQUAL begin OR NOT sdk MATCHES "r1_pending pending;" OR
   NOT sdk MATCHES "s->pending=" OR NOT sdk MATCHES "r1_pending.h")
  message(FATAL_ERROR "Unexpected pending event template")
endif()
string(SUBSTRING "${sdk}" 0 ${begin} head)
string(SUBSTRING "${sdk}" ${stop} -1 tail)
set(decision [=[    fsmn_event e={FSMN_SDK_ABI,0,s->segment,frame,0,s->origin+dependency,s->origin+delivery};
    int keyword=r1_pending_step(&s->pending,&s->history,&s->detector,frame,best,
                                logits,!s->frame_fn,s->frame_fn ? NULL : pcr02_partial,s->core,&e);
    if (keyword<0) return FSMN_BACKEND_ERROR;
    if (!s->frame_fn) pcr02_select_original(s->core,r1_original_suffix(&s->history,frame+1));
    if (keyword) {
]=])
string(CONCAT sdk "${head}" "${decision}" "${tail}")
string(REPLACE "int rc=r1d_finish(s->core);s->busy=0;" [=[int rc=r1d_finish(s->core);
    fsmn_event e;
    if (!rc && r1_pending_flush(&s->pending,s->origin+s->bytes/2,&e)) {
        s->events++;
        if (s->event_fn && s->event_fn(s->user,&e)) {
            s->busy=0;s->phase=2;s->callback_failed=1;return FSMN_CALLBACK_ERROR;
        }
    }
    s->busy=0;]=] sdk "${sdk}")
if(NOT sdk MATCHES "r1_pending_flush" OR NOT sdk MATCHES "r1_pending_step")
  message(FATAL_ERROR "Missing pending event dispatch or finish")
endif()
target_compile_definitions(r1_repair_test PRIVATE R1_PENDING=1)
if(PCR02_R1_PENDING_COOLDOWN)
  foreach(target IN ITEMS r1_repair_test fsmn_sdk_static)
    target_compile_definitions(${target} PRIVATE R1_PENDING_COOLDOWN=1)
  endforeach()
endif()
if(PCR02_R1_PENDING_PHASE)
  foreach(target IN ITEMS r1_repair_test fsmn_sdk_static)
    target_compile_definitions(${target} PRIVATE R1_PENDING_PHASE=1
      R1_PENDING_STRICT=$<BOOL:${PCR02_R1_PENDING_STRICT}>)
  endforeach()
endif()
add_executable(r1_pending_probe EXCLUDE_FROM_ALL r1_pending_probe.c)
target_include_directories(r1_pending_probe PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(r1_pending_probe PRIVATE fsmn_sdk_static)

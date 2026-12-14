# Private translation unit only. Keep the frame, synchronization and callback code.
set(worker_file "${ai}/wakeup_test/chenyf/native_wakeup.inc")
if(NOT CMAKE_SCRIPT_MODE_FILE)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${worker_file}")
endif()
file(SHA256 "${worker_file}" worker_hash)
if(NOT worker_hash STREQUAL "846a22319ed3885ead7b6d61db823661ca7b4229e4a9b447f1a512cc37e69b0b")
  message(FATAL_ERROR "Unreviewed native wakeup implementation")
endif()
file(READ "${worker_file}" body)
string(REPLACE "std::thread worker;" "pcr02::StackProbe worker;" body "${body}")
string(REPLACE "worker = std::thread(run);" "worker.start(run);" body "${body}")
if(PCR02_FIXED_HIT)
  string(FIND "${body}" "    char result[192];" hit_start)
  string(FIND "${body}" "    if (auto cb = postSound.load())" hit_end)
  if(hit_start LESS 0 OR hit_end LESS_EQUAL hit_start)
    message(FATAL_ERROR "Unexpected native callback template")
  endif()
  string(SUBSTRING "${body}" 0 ${hit_start} prefix)
  string(SUBSTRING "${body}" ${hit_end} -1 suffix)
  set(body "${prefix}")
  string(APPEND body [=[
    // Only the two pinned, unscored research messages are supported.
    static constexpr const char *messages[] = {
        R"({"rlt":[{"keyword":"你好小窝","slot":1,"confidence":-1.000000}],"engine":"kws"})",
        R"({"rlt":[{"keyword":"小窝小窝","slot":0,"confidence":-1.000000}],"engine":"kws"})"
    };
    if (event->keyword_id < 1 || event->keyword_id > 2 ||
        event->slot != 2u - event->keyword_id || event->confidence != -1.f ||
        !event->word || std::strcmp(event->word, event->keyword_id == 1 ? "你好小窝" : "小窝小窝"))
        std::abort();
    if (auto cb = detected.load()) cb(messages[event->keyword_id-1]);
]=] "${suffix}")
endif()
set(wake_source "${CMAKE_CURRENT_BINARY_DIR}/stack_wakeup.cpp")
file(WRITE "${wake_source}" "#include \"wakeup_test.h\"\n#include \"worker_stack.hpp\"\n${body}")

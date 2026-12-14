# Generate a private test translation unit only. Original business tree stays unchanged.
set(input_file "${ai}/wakeup_test/chenyf/native_wakeup.inc")
if(NOT CMAKE_SCRIPT_MODE_FILE)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input_file}")
endif()
file(SHA256 "${input_file}" input_hash)
if(NOT input_hash STREQUAL "846a22319ed3885ead7b6d61db823661ca7b4229e4a9b447f1a512cc37e69b0b")
  message(FATAL_ERROR "Unreviewed native wakeup implementation")
endif()
file(READ "${input_file}" body)
string(REPLACE "    uint64_t seq;" "    uint64_t seq, inputToken;" body "${body}")
string(REPLACE "const uint8_t *, std::size_t) {" "const uint8_t *, std::size_t) { input_wait(view);" body "${body}")
string(REPLACE "if (queued == capacity)" "auto inputId = input_session(view); if (!inputId) return; if (queued == capacity)" body "${body}")
string(REPLACE "frame.seq = view.seq();" "frame.seq = view.seq(); frame.inputToken = inputId;" body "${body}")
string(REPLACE "Frame frame = frames[first];" "Frame frame = frames[first]; currentInput = frame.inputToken;" body "${body}")
string(REPLACE "if (auto cb = detected.load())" "input_barrier(true); if (auto cb = detected.load())" body "${body}")
string(REPLACE "if (auto cb = forwardAudio.load())" "input_barrier(false); if (auto cb = forwardAudio.load())" body "${body}")
set(wake_source "${CMAKE_CURRENT_BINARY_DIR}/token_wakeup.cpp")
file(WRITE "${wake_source}" [=[
#include "wakeup_test.h"
#include <cstdint>
namespace common { class FrameView; }
extern std::uint64_t input_session(const common::FrameView &);
extern void input_wait(const common::FrameView &);
extern void input_barrier(bool);
extern thread_local std::uint64_t currentInput;
]=] "${body}")

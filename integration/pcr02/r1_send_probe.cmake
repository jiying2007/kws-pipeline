# Extract only reviewed function bodies into an offline test namespace.
function(extract_send file sha signature result)
  set(path "${ai}/${file}.cpp")
  if(NOT CMAKE_SCRIPT_MODE_FILE)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  endif()
  file(SHA256 "${path}" digest)
  if(NOT digest STREQUAL sha)
    message(FATAL_ERROR "Unreviewed send source: ${file}")
  endif()
  file(READ "${path}" src)
  string(FIND "${src}" "${signature}" pos)
  if(pos LESS 0)
    message(FATAL_ERROR "Missing ${signature}")
  endif()
  string(SUBSTRING "${src}" ${pos} -1 tail)
  string(FIND "${tail}" "\n}" end)
  if(end LESS 0)
    message(FATAL_ERROR "Missing function end")
  endif()
  math(EXPR size "${end}+2")
  string(SUBSTRING "${tail}" 0 ${size} body)
  set(${result} "${body}" PARENT_SCOPE)
endfunction()
set(client_sha 226028b4586bf662a28ae318445232b972035757c952137930999c887f18ae56)
extract_send(ai_websocket_client ${client_sha} "int AiWebSocketClient::sendBinary(" binary)
extract_send(ai_websocket_client ${client_sha} "int AiWebSocketClient::sendText(" send_text)
extract_send(ai_websocket_client ${client_sha} "void AiWebSocketClient::flushPendingSends()" flush)
extract_send(ai_websocket_manager 8a100f63418c0ac3965590fed1bb8a4535cbc52d2240a983b44b99ff8023aff2 "int AiWebSocketManager::sendBinary(" manager)
extract_send(ai_global_state_machine 7f48abb53b9579cc78aafc7c04091bfb13d9406ff9d713a5f6bbd3c37a876a7f "bool AiGlobalStateMachine::canSendAudio()" active)
extract_send(ai_websocket_api 94a1263caa208ecb95c4e460b3439babf5def8b595bfefb6e8c553c5dd870a09 "static void onAudioCaptured(" callback)
# One consumer. The front stays queued until success, so the error path
# and FIFO semantics are identical. Producers only append to std::deque.
string(REPLACE "::flushPendingSends()" "::flushUnlocked()" alt "${flush}")
string(REPLACE "std::lock_guard<std::mutex>" "std::unique_lock<std::mutex>" alt "${alt}")
string(REPLACE "int sent = lws_write(m_wsi, buf + LWS_PRE, ps.data.size(), wp);"
  "lock.unlock();\n        int sent = lws_write(m_wsi, buf + LWS_PRE, total_len - LWS_PRE, wp);\n        lock.lock();" alt "${alt}")
string(REPLACE "        PendingSend ps;" [=[
        if (bounded && m_sendQueue.size() >= 32) {
            ++refused;
            return -1;
        }
        PendingSend ps;]=] limited "${binary}")
string(REPLACE "::sendBinary(" "::sendLimited(" limited "${limited}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/send_functions.inc" "${active}\n${binary}\n${limited}\n${send_text}\n${manager}\n${callback}\n${flush}\n${alt}\n")

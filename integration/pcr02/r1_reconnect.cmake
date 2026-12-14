# Isolated callback test. Reuse the digest-pinned send functions.
include("${CMAKE_CURRENT_LIST_DIR}/r1_send_probe.cmake")
extract_send(ai_websocket_client ${client_sha} "int AiWebSocketClient::wsCallback(" events)
extract_send(ai_websocket_client ${client_sha} "void AiWebSocketClient::fireEvent(" fire)
extract_send(ai_websocket_client ${client_sha} "void AiWebSocketClient::scheduleReconnect()" schedule)
extract_send(ai_websocket_manager 8a100f63418c0ac3965590fed1bb8a4535cbc52d2240a983b44b99ff8023aff2 "void AiWebSocketManager::wsEventHandler(" handler)
extract_send(ai_websocket_api 94a1263caa208ecb95c4e460b3439babf5def8b595bfefb6e8c553c5dd870a09 "static void onWebSocketState(" state)
# Keep the entire control implementation. Route only the candidate to
# epoch-aware admission and single-consumer draining.
string(REPLACE "    return m_client.sendBinary(data, len);" [=[
    if (m_client.guarded) return m_client.offer(ticket, data, len);
    return m_client.sendBinary(data, len);]=] route "${manager}")
string(REPLACE "        client->flushPendingSends();" [=[
        if (client->guarded) client->drain();
        else client->flushPendingSends();]=] dispatch "${events}")
# Only the manager's single connection greeting is scoped here.
string(REPLACE "m_client.sendText(" "m_client.sendGreeting(" handler "${handler}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/reconnect_functions.inc"
  "${active}\n${binary}\n${send_text}\n${flush}\n${route}\n${callback}\n${handler}\n${fire}\n${schedule}\n${dispatch}\n${state}\n")

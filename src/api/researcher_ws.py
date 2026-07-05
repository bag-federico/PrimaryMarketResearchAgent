"""
Researcher WebSocket endpoint using raw websockets.serve().

Uses the raw websockets library instead of FastAPI's WebSocket wrapper
because FastAPI/Starlette's blocking receive() interferes with the
websockets library's internal ping/pong handler. When the Vite dev
server proxies WebSocket connections, it sends ping frames that must
be answered with pong frames — if the application code blocks the
event loop, pings go unanswered and the proxy closes the connection.

The raw websockets library handles ping/pong automatically at the
protocol level, so this server stays alive through the Vite proxy.

This server runs on port 8001 and is started as a startup event.
The Vite proxy routes /ws/researcher/* to this server.
"""

from __future__ import annotations

import asyncio
import json
import time

import websockets

from src import logger
from src.api.websocket import StateBroadcaster, _state_to_snapshot

# Separate registry for raw websockets connections
_researcher_ws_clients: dict[str, set] = {}

broadcaster = StateBroadcaster()

# Server handle for shutdown
_server = None


async def _researcher_ws_handler(websocket) -> None:
    """Handle a single researcher WebSocket connection."""
    # Extract interview_id from path like /ws/researcher/interview_123
    prefix = "/ws/researcher/"
    # In websockets 15+, the path is on the request object set during handshake
    path = websocket.request.path if hasattr(websocket, "request") and websocket.request else ""
    if not path.startswith(prefix):
        logger.warning("Invalid researcher WS path: %s", path)
        return

    interview_id = path[len(prefix):]
    if not interview_id:
        logger.warning("Empty interview_id in path: %s", path)
        return

    # Register connection
    async with broadcaster._lock:
        if interview_id not in _researcher_ws_clients:
            _researcher_ws_clients[interview_id] = set()
        _researcher_ws_clients[interview_id].add(websocket)

    # Send initial message
    initial = {"type": "initial", "interview_id": interview_id, "timestamp": time.time()}
    await websocket.send(json.dumps(initial))
    logger.info("Researcher connected to interview %s", interview_id)

    try:
        # Main loop — receive messages from the client.
        # The websockets library handles ping/pong automatically at the
        # protocol level, so this loop only needs to handle application
        # messages. receive() properly yields to the event loop between
        # messages, allowing ping/pong processing.
        while True:
            try:
                msg = await asyncio.wait_for(websocket.recv(), timeout=1.0)
            except asyncio.TimeoutError:
                continue  # Keepalive — loop back to allow ping/pong processing
            # We don't actually expect messages from the researcher,
            # but consume them to keep the connection alive.
            logger.debug("Researcher sent unexpected message: %s", msg[:100])
    except websockets.ConnectionClosed as e:
        logger.info("Researcher connection closed (code=%s, reason=%s) for interview %s", e.code, e.reason, interview_id)
    except Exception:
        logger.exception("Error in researcher WS handler for interview %s", interview_id)
    finally:
        async with broadcaster._lock:
            _researcher_ws_clients.get(interview_id, set()).discard(websocket)
            if not _researcher_ws_clients.get(interview_id):
                _researcher_ws_clients.pop(interview_id, None)
        logger.info("Researcher disconnected from interview %s", interview_id)


# Override the broadcaster's researcher client management to use raw websockets
async def broadcast_state(self, interview_id: str, state) -> None:  # type: ignore[override]
    """Broadcast a state snapshot to all researcher clients (raw websockets)."""
    snapshot = _state_to_snapshot(state)
    # Wrap in {type: "state", data: ...} so useResearcherWS.ts can detect it
    snapshot_json = json.dumps({"type": "state", "data": snapshot})

    async with self._lock:
        clients = _researcher_ws_clients.get(interview_id, set())
        disconnected: set = set()

        for ws in list(clients):
            try:
                await ws.send(snapshot_json)
            except Exception:
                disconnected.add(ws)

        for ws in disconnected:
            clients.discard(ws)
        if not clients:
            _researcher_ws_clients.pop(interview_id, None)


# Patch the broadcaster to use raw websockets clients
StateBroadcaster.broadcast_state = broadcast_state  # type: ignore[assignment]


async def start_researcher_ws_server(host: str = "127.0.0.1", port: int = 8001) -> None:
    """Start the researcher WebSocket server using raw websockets.serve()."""
    global _server
    logger.info("[researcher_ws] Starting on %s:%d", host, port)
    _server = await websockets.serve(
        _researcher_ws_handler,
        host,
        port,
        ping_interval=20,
        ping_timeout=20,
        close_timeout=5,
        max_size=2 * 1024 * 1024,
        max_queue=256,
    )
    logger.info("[researcher_ws] Server started on %s:%d", host, port)


async def stop_researcher_ws_server() -> None:
    """Stop the researcher WebSocket server."""
    global _server
    if _server:
        _server.close()
        await _server.wait_closed()
        _server = None
        logger.info("[researcher_ws] Server stopped")

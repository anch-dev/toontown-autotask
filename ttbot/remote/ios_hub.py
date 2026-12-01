"""LAN bridge hub for an iPhone-hosted Toontown client.

The desktop AutoTask process owns this hub. The iOS app connects over the
local network, streams JPEG frames as binary WebSocket messages, and receives
JSON input commands. No cloud relay or third-party account is involved.
"""
from __future__ import annotations

import asyncio
import hmac
import threading
import time
from typing import Any

import numpy as np
import cv2


class IOSDeviceHub:
    def __init__(self, host: str = "0.0.0.0", port: int = 8765, token: str = ""):
        self.host, self.port, self.token = host, int(port), token
        self.bound_port = int(port)
        self._loop = None
        self._thread = None
        self._ready = threading.Event()
        self._ws = None
        self._lock = threading.RLock()
        self._frame = None
        self._frame_stamp = None
        self._css_width = None
        self._css_height = None
        self._closed = False
        self._startup_error = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return self
        self._thread = threading.Thread(target=self._run, name="autotask-ios-hub", daemon=True)
        self._thread.start()
        if not self._ready.wait(10):
            raise RuntimeError("Timed out starting the iOS bridge")
        if self._startup_error:
            raise RuntimeError(f"Could not start iOS bridge: {self._startup_error}") from self._startup_error
        return self

    def _run(self):
        try:
            from aiohttp import web
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            app = web.Application(client_max_size=8 * 1024 * 1024)
            app.router.add_get("/device", self._handle_device)
            runner = web.AppRunner(app)
            loop.run_until_complete(runner.setup())
            site = web.TCPSite(runner, self.host, self.port)
            loop.run_until_complete(site.start())
            self._runner = runner
            # Expose the actual port when port=0 is used by integration tests
            # or by callers that need an OS-assigned free port.
            sockets = getattr(getattr(site, "_server", None), "sockets", None) or []
            if sockets:
                self.bound_port = int(sockets[0].getsockname()[1])
            self._ready.set()
            loop.run_forever()
            loop.run_until_complete(runner.cleanup())
            loop.close()
        except BaseException as exc:
            self._startup_error = exc
            self._ready.set()

    async def _handle_device(self, request):
        from aiohttp import web
        supplied = request.query.get("token", "")
        if not self.token or not hmac.compare_digest(supplied, self.token):
            raise web.HTTPUnauthorized(text="Invalid AutoTask bridge token")
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=8 * 1024 * 1024)
        await ws.prepare(request)
        with self._lock:
            old = self._ws
            self._ws = ws
        if old is not None and not old.closed:
            await old.close(message=b"Replaced by a newer device connection")
        try:
            async for message in ws:
                if message.type == web.WSMsgType.BINARY:
                    encoded = np.frombuffer(message.data, dtype=np.uint8)
                    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                    if (frame is not None and frame.ndim == 3
                            and 120 <= frame.shape[0] <= 4096
                            and 160 <= frame.shape[1] <= 4096):
                        with self._lock:
                            self._frame = np.ascontiguousarray(frame)
                            self._frame_stamp = time.perf_counter()
                elif message.type == web.WSMsgType.TEXT:
                    import json
                    try:
                        metadata = json.loads(message.data)
                        if metadata.get("type") == "frameMeta":
                            width = int(metadata.get("width", 0))
                            height = int(metadata.get("height", 0))
                            if 1 <= width <= 8192 and 1 <= height <= 8192:
                                with self._lock:
                                    self._css_width = width
                                    self._css_height = height
                    except (ValueError, TypeError):
                        pass
                elif message.type in (web.WSMsgType.ERROR, web.WSMsgType.CLOSE):
                    break
        finally:
            with self._lock:
                if self._ws is ws:
                    self._ws = None
        return ws

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._ws is not None and not self._ws.closed

    def latest_frame(self):
        with self._lock:
            if self._frame is None:
                raise RuntimeError("No iPhone frame received yet; connect AutoTask on the iPhone first")
            return self._frame.copy(), self._frame_stamp

    def coordinate_size(self):
        with self._lock:
            return self._css_width, self._css_height

    def send(self, command: dict[str, Any], timeout: float = 2.0):
        with self._lock:
            ws = self._ws
            loop = self._loop
        if ws is None or ws.closed or loop is None:
            raise RuntimeError("iPhone is not connected to the AutoTask bridge")
        future = asyncio.run_coroutine_threadsafe(ws.send_json(command), loop)
        return future.result(timeout=timeout)

    def close(self):
        self._closed = True
        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(timeout=3)


_active_hub = None
_active_lock = threading.Lock()


def install_hub(hub: IOSDeviceHub | None):
    global _active_hub
    with _active_lock:
        _active_hub = hub


def active_hub() -> IOSDeviceHub:
    with _active_lock:
        hub = _active_hub
    if hub is None:
        raise RuntimeError("iOS bridge is not started. Start IOSDeviceHub and install_hub() first.")
    return hub

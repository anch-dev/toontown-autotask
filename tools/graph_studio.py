"""Graph Studio: a browser-based tool for building navigation graphs.

Replaces the old Tkinter graph_creator.py. The Python backend owns the
graph state (graph_studio_state.StudioState) and the live position feed;
the browser page (graph_studio.html) is the view/controller, connected
over a websocket.

Run:
  .\\venv\\Scripts\\python.exe graph_studio.py            # live mode
  .\\venv\\Scripts\\python.exe graph_studio.py --sim      # simulator, no game

Live mode mirrors navigate_street.py's capture pipeline: DXCam capture,
coordinate OCR, heading cache, median smoothing. The F1 refresh is only
ever pressed while the Toontown window is in the foreground, so the
hotkey can never spam another application. See GRAPH_STUDIO.md.
"""

from __future__ import annotations

from ttbot.paths import GRAPHS_JSON

import argparse
import asyncio
import json
import threading
import time
import webbrowser
from collections import deque
from math import cos, radians, sin
from pathlib import Path

from aiohttp import WSMsgType, web

from tools.graph_studio_state import StudioState
from ttbot.navigation.navigation import game_heading_to_math

HTML_PATH = Path(__file__).with_name("graph_studio.html")
BROADCAST_HZ = 12.0
DEFAULT_WINDOW = "Toontown Rewritten"


class SimFeed:
    """Fake toon integrated from WASD/arrow key state sent by the browser."""

    SPEED = 28.0  # world units per second, roughly a running toon
    REVERSE_SPEED = 14.0
    TURN = 150.0  # degrees per second

    def __init__(self, x: float = 0.0, y: float = 0.0, heading: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.heading = float(heading)
        self.keys: set[str] = set()

    def set_keys(self, keys: object) -> None:
        allowed = ("up", "down", "left", "right")
        self.keys = {key for key in keys if key in allowed} if isinstance(
            keys, (list, set, tuple)
        ) else set()

    def step(self, dt: float) -> None:
        if "left" in self.keys:
            self.heading = (self.heading + self.TURN * dt) % 360.0
        if "right" in self.keys:
            self.heading = (self.heading - self.TURN * dt) % 360.0
        speed = 0.0
        if "up" in self.keys and "down" not in self.keys:
            speed = self.SPEED
        elif "down" in self.keys and "up" not in self.keys:
            speed = -self.REVERSE_SPEED
        if speed:
            angle = radians(game_heading_to_math(self.heading))
            self.x += cos(angle) * speed * dt
            self.y += sin(angle) * speed * dt

    def sample(self) -> dict[str, object]:
        return {
            "x": self.x,
            "y": self.y,
            "h": self.heading,
            "lock": "OK",
            "window": "simulator",
            "foreground": True,
        }

    def stop(self) -> None:
        pass


class LiveFeed(threading.Thread):
    """Capture + coordinate OCR thread, mirroring navigate_street's loop.

    Publishes the latest smoothed x/y/heading sample for the server to
    stream. The F1 coordinate refresh is only pressed while Toontown is
    the foreground window; while it is not, the sample is marked STALE so
    auto-record never drops nodes off frozen coordinates.
    """

    def __init__(
        self,
        window_title: str,
        *,
        f1_settle: float = 0.01,
        fps: float = 12.0,
    ) -> None:
        super().__init__(daemon=True, name="graph-studio-live-feed")
        self.window_title = window_title
        self.f1_settle = f1_settle
        self.fps = max(fps, 1.0)
        self._lock = threading.Lock()
        self._sample: dict[str, object] = {
            "lock": "LOST",
            "window": "searching",
            "foreground": False,
        }
        self._stop = threading.Event()

    def sample(self) -> dict[str, object]:
        with self._lock:
            return dict(self._sample)

    def _publish(self, **fields: object) -> None:
        with self._lock:
            self._sample.update(fields)

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:  # pragma: no cover - needs the game + GPU capture
        import cv2 as cv
        import numpy as np
        import pyautogui as pg
        import win32gui

        from ttbot.capture.apply_filter import FilterApplier
        from ttbot.capture.dxcam_capture import DXCamCapture
        from ttbot.mission.navigate_street import (
            COORDINATE_FRAME_SIZE,
            HeadingCache,
            circular_mean,
        )

        pg.PAUSE = 0
        capture = None
        while capture is None and not self._stop.is_set():
            try:
                capture = DXCamCapture(self.window_title)
            except Exception:
                self._publish(lock="LOST", window="not found", foreground=False)
                self._stop.wait(2.0)
        if capture is None:
            return

        coordinate_filter = FilterApplier("coord-detector").filters[0]
        coordinate_crops = coordinate_filter.config["crops"]
        coordinate_roi = (
            min(crop["top_left"][0] for crop in coordinate_crops),
            min(crop["top_left"][1] for crop in coordinate_crops),
            max(crop["bottom_right"][0] for crop in coordinate_crops),
            max(crop["bottom_right"][1] for crop in coordinate_crops),
        )
        capture.start_stream(target_fps=round(self.fps))
        heading_cache = HeadingCache()
        samples: deque[dict[str, float]] = deque(maxlen=5)
        lost_since: float | None = None
        frame_period = 1.0 / self.fps
        try:
            while not self._stop.is_set():
                started = time.perf_counter()
                foreground_window = win32gui.GetForegroundWindow()
                foreground = (
                    foreground_window == capture.hwnd
                    or win32gui.GetWindowText(foreground_window)
                    == self.window_title
                )
                if foreground:
                    # CRITICAL: F1 goes to whatever window has focus, so it
                    # is only pressed while Toontown is the foreground app.
                    pg.press("f1")
                    if self.f1_settle > 0:
                        time.sleep(self.f1_settle)
                frame = capture.get_screenshot()
                expected_width, expected_height = COORDINATE_FRAME_SIZE
                if frame.shape[:2] != (expected_height, expected_width):
                    frame = cv.resize(
                        frame,
                        COORDINATE_FRAME_SIZE,
                        interpolation=cv.INTER_AREA,
                    )
                result = coordinate_filter.detector.detect(frame, coordinate_roi)
                coordinate, _ = heading_cache.resolve(result.coordinates)
                if all(key in coordinate for key in ("x", "y", "h")):
                    samples.append(coordinate)
                    lost_since = None
                else:
                    if lost_since is None:
                        lost_since = time.monotonic()
                    if time.monotonic() - lost_since >= 0.25:
                        samples.clear()
                if len(samples) == samples.maxlen:
                    self._publish(
                        x=float(np.median([sample["x"] for sample in samples])),
                        y=float(np.median([sample["y"] for sample in samples])),
                        h=circular_mean([sample["h"] for sample in samples]),
                        lock="OK" if foreground else "STALE",
                        window="found",
                        foreground=foreground,
                    )
                else:
                    self._publish(
                        lock="LOST",
                        window="found",
                        foreground=foreground,
                    )
                elapsed = time.perf_counter() - started
                if elapsed < frame_period:
                    time.sleep(frame_period - elapsed)
        finally:
            capture.stop_stream()


class HotkeyThread(threading.Thread):
    """Edge-triggered global record hotkey polled via GetAsyncKeyState."""

    def __init__(self, virtual_key: int, on_press) -> None:
        super().__init__(daemon=True, name="graph-studio-hotkey")
        self.virtual_key = virtual_key
        self.on_press = on_press
        self._down = False
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:  # pragma: no cover - needs real keyboard state
        import win32api

        while not self._stop.wait(0.02):
            down = bool(
                win32api.GetAsyncKeyState(self.virtual_key) & 0x8000
            )
            if down and not self._down:
                self.on_press()
            self._down = down


class Studio:
    """Websocket API glueing StudioState to the browser and position feed."""

    def __init__(
        self,
        state: StudioState,
        feed: SimFeed | LiveFeed,
        *,
        sim: bool,
        record_key: str,
    ) -> None:
        self.state = state
        self.feed = feed
        self.sim = sim
        self.record_key = record_key
        self.clients: set[web.WebSocketResponse] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    # -------------------------------------------------- position handling

    def current_position(self) -> tuple[float, float] | None:
        sample = self.feed.sample()
        if sample.get("lock") == "OK" and "x" in sample:
            return (float(sample["x"]), float(sample["y"]))
        return None

    def hotkey_pressed(self) -> None:
        """Called from the hotkey thread on the record key's rising edge."""
        sample = self.feed.sample()
        if not self.sim and not sample.get("foreground"):
            # Only act while the game has focus; typing the record letter
            # into the browser or any other app must never drop nodes.
            return
        if self.loop is not None:
            asyncio.run_coroutine_threadsafe(self._record_safely(), self.loop)

    async def _record_safely(self) -> None:
        try:
            await self._do_record()
        except ValueError as error:
            await self.broadcast({"type": "error", "message": str(error)})

    async def _do_record(self) -> None:
        position = self.current_position()
        if position is None:
            raise ValueError("Cannot record: no coordinate lock")
        node = self.state.record(position)
        await self.broadcast(
            {"type": "info", "message": f"Recorded node {node}"}
        )
        await self.broadcast_state()

    async def broadcaster(self) -> None:
        last = time.perf_counter()
        while True:
            await asyncio.sleep(1.0 / BROADCAST_HZ)
            now = time.perf_counter()
            dt = min(now - last, 0.25)
            last = now
            if self.sim:
                self.feed.step(dt)
            sample = self.feed.sample()
            recorded = None
            if sample.get("lock") == "OK" and "x" in sample:
                recorded = self.state.maybe_auto_record(
                    (float(sample["x"]), float(sample["y"]))
                )
            message = {"type": "pos", **sample}
            if recorded is not None:
                message["auto_recorded"] = recorded
            await self.broadcast(message)
            if recorded is not None:
                await self.broadcast_state()

    # -------------------------------------------------- websocket plumbing

    async def broadcast(self, message: dict[str, object]) -> None:
        dead = []
        for client in self.clients:
            try:
                await client.send_json(message)
            except (ConnectionError, RuntimeError):
                dead.append(client)
        for client in dead:
            self.clients.discard(client)

    async def broadcast_state(self) -> None:
        await self.broadcast({"type": "state", **self.state.view()})

    async def index(self, request: web.Request) -> web.FileResponse:
        return web.FileResponse(HTML_PATH)

    async def ws_handler(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30.0)
        await ws.prepare(request)
        self.clients.add(ws)
        try:
            await ws.send_json(
                {
                    "type": "hello",
                    "mode": "sim" if self.sim else "live",
                    "record_key": self.record_key,
                    "graphs_path": str(self.state.path),
                }
            )
            await ws.send_json({"type": "state", **self.state.view()})
            async for message in ws:
                if message.type != WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(message.data)
                except json.JSONDecodeError:
                    continue
                try:
                    await self.dispatch(data)
                except ValueError as error:
                    await ws.send_json(
                        {"type": "error", "message": str(error)}
                    )
        finally:
            self.clients.discard(ws)
        return ws

    async def dispatch(self, data: dict[str, object]) -> None:
        cmd = data.get("cmd")
        state = self.state
        if cmd == "keys":
            if self.sim:
                self.feed.set_keys(data.get("down", []))
            return
        if cmd == "record":
            await self._do_record()
            return
        if cmd == "select":
            state.select(data.get("id"))
        elif cmd == "select_edge":
            edge = data.get("edge")
            state.select_edge(None if edge is None else (edge[0], edge[1]))
        elif cmd == "delete_edge":
            state.delete_edge(data["a"], data["b"])
        elif cmd == "set_create_mode":
            state.set_create_mode(str(data["mode"]))
        elif cmd == "add_node":
            state.add_node(
                float(data["x"]),
                float(data["y"]),
                connect=bool(data.get("connect")),
            )
        elif cmd == "move_node":
            state.move_node(data["id"], float(data["x"]), float(data["y"]))
        elif cmd == "delete_node":
            state.delete_node(data["id"])
        elif cmd == "toggle_edge":
            state.toggle_edge(data["a"], data["b"])
        elif cmd == "set_field":
            state.set_field(data["id"], data["field"], data.get("value"))
        elif cmd == "set_edge_width":
            state.set_edge_width(data["a"], data["b"], data.get("value"))
        elif cmd == "undo":
            state.undo()
        elif cmd == "redo":
            state.redo()
        elif cmd == "auto_record":
            state.set_auto_record(
                enabled=data.get("enabled"),
                spacing=data.get("spacing"),
            )
        elif cmd == "save":
            state.save()
            await self.broadcast(
                {"type": "info", "message": f'Saved "{state.name}"'}
            )
        elif cmd == "switch":
            state.load(str(data["name"]))
        elif cmd == "new":
            state.new_graph(str(data["name"]))
        elif cmd == "duplicate":
            state.duplicate(str(data["name"]))
        elif cmd == "rename":
            state.rename(str(data["name"]))
        elif cmd == "delete_graph":
            state.delete_graph(str(data["name"]))
        else:
            raise ValueError(f"Unknown command: {cmd}")
        await self.broadcast_state()


def sim_start_position(state: StudioState) -> tuple[float, float]:
    positions = [
        data["pos"] for _, data in state.graph.nodes(data=True)
    ]
    if not positions:
        return (0.0, 0.0)
    return (
        sum(position[0] for position in positions) / len(positions),
        sum(position[1] for position in positions) / len(positions),
    )


def build_app(studio: Studio, *, open_url: str | None) -> web.Application:
    app = web.Application()
    app.router.add_get("/", studio.index)
    app.router.add_get("/ws", studio.ws_handler)

    async def on_startup(app: web.Application) -> None:
        studio.loop = asyncio.get_running_loop()
        app["broadcaster"] = asyncio.create_task(studio.broadcaster())
        if open_url is not None:
            webbrowser.open(open_url)

    async def on_cleanup(app: web.Application) -> None:
        app["broadcaster"].cancel()
        studio.feed.stop()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sim",
        action="store_true",
        help="simulator mode: no game needed, drive a fake toon with WASD",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--graphs", type=Path, default=GRAPHS_JSON)
    parser.add_argument(
        "--graph", default=None, help="graph name to open at startup"
    )
    parser.add_argument("--window", default=DEFAULT_WINDOW)
    parser.add_argument(
        "--record-key",
        default="n",
        help="global record hotkey letter, live mode only (default: %(default)s)",
    )
    parser.add_argument("--f1-settle", type=float, default=0.01)
    parser.add_argument(
        "--fps", type=float, default=12.0, help="capture/OCR rate in live mode"
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="do not open the page in a browser automatically",
    )
    args = parser.parse_args()

    state = StudioState(args.graphs, args.graph)
    record_key = (args.record_key or "n")[0]
    hotkey = None
    if args.sim:
        feed: SimFeed | LiveFeed = SimFeed(*sim_start_position(state))
    else:
        feed = LiveFeed(
            args.window, f1_settle=args.f1_settle, fps=args.fps
        )
        feed.start()

    studio = Studio(
        state, feed, sim=args.sim, record_key=record_key.upper()
    )
    if not args.sim:
        hotkey = HotkeyThread(ord(record_key.upper()), studio.hotkey_pressed)
        hotkey.start()

    url = f"http://127.0.0.1:{args.port}/"
    mode = "simulator" if args.sim else f'live (window "{args.window}")'
    print(f"Graph Studio [{mode}] serving {args.graphs} at {url}")
    if not args.sim:
        print(
            f"Global record hotkey: {record_key.upper()} "
            "(fires only while Toontown has focus)"
        )
    app = build_app(studio, open_url=None if args.no_browser else url)
    try:
        web.run_app(app, host="127.0.0.1", port=args.port, print=None)
    finally:
        if hotkey is not None:
            hotkey.stop()


if __name__ == "__main__":
    main()

from __future__ import annotations

import time

import numpy as np

from ttbot.capture.ios_capture import IOSCapture
from ttbot.input import ios_input


class FakeHub:
    def __init__(self):
        self.frame = np.zeros((600, 800, 3), dtype=np.uint8)
        self.stamp = time.perf_counter()
        self.commands = []
    @property
    def connected(self): return True
    def latest_frame(self): return self.frame.copy(), self.stamp
    def coordinate_size(self): return 400, 300
    def send(self, command): self.commands.append(command)


def test_ios_capture_exposes_latest_frame(monkeypatch):
    hub = FakeHub()
    monkeypatch.setattr("ttbot.capture.ios_capture.active_hub", lambda: hub)
    capture = IOSCapture()
    frame = capture.get_screenshot()
    assert frame.shape == (600, 800, 3)
    assert capture.region == (0, 0, 800, 600)
    assert capture.frame_age_ms() is not None
    assert capture.latest_frame_time() == hub.stamp
    assert capture.focus() and capture.is_foreground()


def test_ios_input_normalizes_keys_and_releases(monkeypatch):
    hub = FakeHub()
    monkeypatch.setattr(ios_input, "active_hub", lambda: hub)
    device = ios_input.IOSInput()
    device.key_down("up")
    device.key_down("up")
    device.key_up("up")
    device.press("space")
    assert hub.commands == [
        {"type": "input", "action": "keyDown", "key": "ArrowUp"},
        {"type": "input", "action": "keyUp", "key": "ArrowUp"},
        {"type": "input", "action": "keyPress", "key": " "},
    ]


def test_ios_input_scales_pointer_coordinates_to_css_viewport(monkeypatch):
    hub = FakeHub()
    monkeypatch.setattr(ios_input, "active_hub", lambda: hub)
    device = ios_input.IOSInput()
    device.move_to(400, 300)
    device.click(200, 100)
    assert hub.commands == [
        {"type": "input", "action": "pointerMove", "x": 200, "y": 150},
        {"type": "input", "action": "click", "x": 100, "y": 50},
    ]


def test_ios_input_dry_run_does_not_send(monkeypatch):
    hub = FakeHub()
    monkeypatch.setattr(ios_input, "active_hub", lambda: hub)
    device = ios_input.IOSInput(dry_run=True)
    device.key_down("left")
    device.click(100, 100)
    assert hub.commands == []

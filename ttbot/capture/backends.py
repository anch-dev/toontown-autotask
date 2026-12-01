"""Pick a capture backend by name.

One place so the three drivers share a spelling and a default, and so the
import stays LAZY: ``import dxcam`` binds Desktop Duplication and calls
``SetProcessDpiAwareness`` as a side effect, and ``windows_capture`` loads a
native module -- neither should happen because the other one was asked for.
"""
from __future__ import annotations

#: ``--capture-backend`` choices, in the order they should be tried.
BACKENDS = ("wgc", "dxcam", "browser", "ios")

#: The default.  WGC because it is the one that can read a window with
#: something on top of it, and because it measured cheaper on both CPU and GPU
#: (see :mod:`ttbot.capture.wgc_capture`).  ``dxcam`` stays a one-flag retreat:
#: it is what every recording on disk was captured through.
DEFAULT_BACKEND = "wgc"


def create_capture(backend: str, window_name: str | None, *, cdp_url: str = "http://127.0.0.1:9222"):
    """Build the capture object for ``backend``.

    Raises ``ValueError`` for an unknown name rather than falling back, so a
    typo in a long unattended command line fails at start-up instead of
    quietly running the wrong backend all night.
    """
    if backend == "dxcam":
        from ttbot.capture.dxcam_capture import DXCamCapture

        return DXCamCapture(window_name)
    if backend == "wgc":
        from ttbot.capture.wgc_capture import WgcCapture

        return WgcCapture(window_name)
    if backend == "browser":
        from ttbot.capture.browser_capture import BrowserCapture

        return BrowserCapture(window_name, cdp_url=cdp_url)
    if backend == "ios":
        from ttbot.capture.ios_capture import IOSCapture

        return IOSCapture(window_name)
    raise ValueError(
        f"unknown capture backend {backend!r}; expected one of "
        + ", ".join(BACKENDS)
    )

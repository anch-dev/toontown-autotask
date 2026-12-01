"""Thread-affine Playwright session shared by capture and input adapters.

Playwright's synchronous API is bound to the thread that created it. AutoTask
issues some input from worker threads, so all browser operations are marshalled
onto one dedicated owner thread rather than calling Playwright from mission
threads directly.
"""
from __future__ import annotations

from concurrent.futures import Future
from queue import Queue
from threading import Event, Lock, Thread


class BrowserSession:
    def __init__(self, cdp_url: str, page_url: str | None = None):
        self.cdp_url = cdp_url
        self.page_url = page_url
        self._queue: Queue = Queue()
        self._ready = Event()
        self._startup_error = None
        self._thread = Thread(
            target=self._run, name="autotask-browser-cdp", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(20):
            raise RuntimeError("Timed out connecting to the Chromium CDP endpoint")
        if self._startup_error is not None:
            raise RuntimeError(str(self._startup_error)) from self._startup_error

    def _run(self):
        playwright = None
        try:
            from playwright.sync_api import sync_playwright
            playwright = sync_playwright().start()
            browser = playwright.chromium.connect_over_cdp(self.cdp_url)
            contexts = browser.contexts
            if not contexts:
                raise RuntimeError(
                    "No browser context at the CDP endpoint. Open the Toontown "
                    "game tab in the debugging browser first."
                )
            context = contexts[0]
            pages = list(context.pages)
            page = None
            if self.page_url:
                page = next((p for p in pages if p.url.startswith(self.page_url)), None)
            if page is None:
                page = next((p for p in pages if "toontown.puffsco.com" in p.url), None)
            if page is None:
                for candidate in pages:
                    try:
                        if candidate.locator("canvas").count():
                            page = candidate
                            break
                    except Exception:
                        pass
            if page is None and pages:
                page = pages[-1]
            if page is None:
                raise RuntimeError(
                    "No browser tab found. Open "
                    "https://toontown.puffsco.com/play/?install=0 first."
                )
            self._page = page
            page.bring_to_front()
            self._ready.set()
            while True:
                item = self._queue.get()
                if item is None:
                    break
                method, args, future = item
                if future.set_running_or_notify_cancel():
                    try:
                        future.set_result(self._dispatch(method, args))
                    except BaseException as exc:
                        future.set_exception(exc)
        except BaseException as exc:
            self._startup_error = exc
            self._ready.set()
        finally:
            if playwright is not None:
                try:
                    playwright.stop()
                except Exception:
                    pass

    def _dispatch(self, method, args):
        page = self._page
        if method == "screenshot":
            # Let Chromium paint at least one frame after the caller's input.
            page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => resolve()))")
            return page.screenshot(type="png", full_page=False, animations="disabled")
        if method == "dimensions":
            return page.evaluate(
                "() => ({width: window.innerWidth, height: window.innerHeight})"
            )
        if method == "focus":
            page.bring_to_front()
            return True
        if method == "visible":
            return page.evaluate("() => document.visibilityState === 'visible'")
        if method == "key_down":
            return page.keyboard.down(args[0])
        if method == "key_up":
            return page.keyboard.up(args[0])
        if method == "key_press":
            return page.keyboard.press(args[0])
        if method == "mouse_move":
            return page.mouse.move(args[0], args[1])
        if method == "mouse_click":
            return page.mouse.click(args[0], args[1])
        if method == "mouse_down":
            return page.mouse.down()
        if method == "mouse_up":
            return page.mouse.up()
        raise ValueError(f"Unknown browser-session operation: {method}")

    def call(self, method: str, *args):
        if not self._thread.is_alive():
            raise RuntimeError("Chromium CDP session is no longer running")
        future = Future()
        self._queue.put((method, args, future))
        return future.result(timeout=15)

    def close(self):
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout=5)


_session = None
_session_lock = Lock()


def start_session(cdp_url: str, page_url: str | None = None) -> BrowserSession:
    global _session
    with _session_lock:
        if _session is not None:
            _session.close()
        _session = BrowserSession(cdp_url, page_url)
        return _session


def active_session() -> BrowserSession:
    if _session is None:
        raise RuntimeError("Browser CDP session has not been started")
    return _session


def stop_session(session: BrowserSession):
    global _session
    with _session_lock:
        if _session is session:
            _session = None
        session.close()

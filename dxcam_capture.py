import numpy as np
import win32gui
import dxcam
from threading import Thread, Lock


class DXCamCapture:

    stopped = True
    lock = None
    screenshot = None
    w = 0
    h = 0
    hwnd = None
    region = None
    offset_x = 0
    offset_y = 0

    def __init__(self, window_name=None):
        self.lock = Lock()

        if window_name is None:
            self.hwnd = win32gui.GetDesktopWindow()
        else:
            self.hwnd = win32gui.FindWindow(None, window_name)
            if not self.hwnd:
                raise Exception('Window not found: {}'.format(window_name))

        window_rect = win32gui.GetWindowRect(self.hwnd)

        border_pixels = 11
        titlebar_pixels = 45
        left   = window_rect[0] + border_pixels
        top    = window_rect[1] + titlebar_pixels
        right  = window_rect[2] - border_pixels
        bottom = window_rect[3] - border_pixels

        self.region = (left, top, right, bottom)
        self.w = right - left
        self.h = bottom - top
        self.offset_x = left
        self.offset_y = top

        self.camera = dxcam.create(output_color="BGR")

    def get_screenshot(self):
        frame = self.camera.grab(region=self.region)
        while frame is None:
            frame = self.camera.grab(region=self.region)
        return np.ascontiguousarray(frame)

    @staticmethod
    def list_window_names():
        def winEnumHandler(hwnd, ctx):
            if win32gui.IsWindowVisible(hwnd):
                print(hex(hwnd), win32gui.GetWindowText(hwnd))
        win32gui.EnumWindows(winEnumHandler, None)

    def get_screen_position(self, pos):
        return (pos[0] + self.offset_x, pos[1] + self.offset_y)

    def start(self):
        self.stopped = False
        t = Thread(target=self.run)
        t.start()

    def stop(self):
        self.stopped = True

    def run(self):
        while not self.stopped:
            screenshot = self.get_screenshot()
            self.lock.acquire()
            self.screenshot = screenshot
            self.lock.release()

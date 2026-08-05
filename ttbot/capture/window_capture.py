"""MIT License

Copyright (c) 2023 Ben Johnson
"""

import numpy as np
import win32gui, win32ui, win32con
import traceback
from threading import Thread, Lock

class WindowCapture:

    # threading properties
    stopped = True
    lock = None
    screenshot = None
    # properties
    w = 0
    h = 0
    hwnd = None
    cropped_x = 0
    cropped_y = 0
    offset_x = 0
    offset_y = 0

    # constructor
    def __init__(self, window_name=None):
        # create a thread lock object
        self.lock = Lock()

        # find the handle for the window we want to capture.
        # if no window name is given, capture the entire screen
        if window_name is None:
            self.hwnd = win32gui.GetDesktopWindow()
        else:
            self.hwnd = win32gui.FindWindow(None, window_name)
            if not self.hwnd:
                raise Exception('Window not found: {}'.format(window_name))

        # get the window size
        window_rect = win32gui.GetWindowRect(self.hwnd)
        self.w = window_rect[2] - window_rect[0]
        self.h = window_rect[3] - window_rect[1]

        # account for the window border and titlebar and cut them off
        border_pixels = 8
        titlebar_pixels = 30
        self.w = self.w - (border_pixels * 2)
        self.h = self.h - titlebar_pixels - border_pixels
        self.cropped_x = border_pixels
        self.cropped_y = titlebar_pixels

        # set the cropped coordinates offset so we can translate screenshot
        # images into actual screen positions
        self.offset_x = window_rect[0] + self.cropped_x
        self.offset_y = window_rect[1] + self.cropped_y

    def get_screenshot(self):

        # get the window image data
        print(f'[dbg] hwnd={self.hwnd} w={self.w} h={self.h} cropped=({self.cropped_x},{self.cropped_y})')
        print(f'[dbg] window visible: {win32gui.IsWindowVisible(self.hwnd)}, iconic: {win32gui.IsIconic(self.hwnd)}')

        print('[dbg] step 1: GetWindowDC')
        wDC = win32gui.GetWindowDC(self.hwnd)
        print(f'[dbg] step 2: CreateDCFromHandle wDC={wDC}')
        dcObj = win32ui.CreateDCFromHandle(wDC)
        print('[dbg] step 3: CreateCompatibleDC')
        cDC = dcObj.CreateCompatibleDC()
        print('[dbg] step 4: CreateBitmap')
        dataBitMap = win32ui.CreateBitmap()
        print('[dbg] step 5: CreateCompatibleBitmap')
        dataBitMap.CreateCompatibleBitmap(dcObj, self.w, self.h)
        print('[dbg] step 6: SelectObject')
        cDC.SelectObject(dataBitMap)
        print(f'[dbg] cDC handle: {cDC.GetSafeHdc()}, dcObj handle: {dcObj.GetSafeHdc()}')
        print('[dbg] step 7: BitBlt')
        result = cDC.BitBlt((0, 0), (self.w, self.h), dcObj, (self.cropped_x, self.cropped_y), win32con.SRCCOPY)
        print(f'[dbg] BitBlt result: {result}')

        # convert the raw data into a format opencv can read
        print('[dbg] step 8: SaveBitmapFile')
        dataBitMap.SaveBitmapFile(cDC, 'debug.bmp')
        print('[dbg] step 9: GetBitmapBits')
        signedIntsArray = dataBitMap.GetBitmapBits(True)
        print(f'[dbg] step 10: frombuffer len={len(signedIntsArray)}')
        img = np.frombuffer(signedIntsArray, dtype='uint8')
        print(f'[dbg] step 11: reshape to ({self.h}, {self.w}, 4), img size={img.size}')
        img.shape = (self.h, self.w, 4)
        print(f'[dbg] pixel sample [0,0]: {img[0,0]}, [100,100]: {img[100,100]}, nonzero pixels: {np.count_nonzero(img[:,:,0])}')

        # free resources
        dcObj.DeleteDC()
        cDC.DeleteDC()
        win32gui.ReleaseDC(self.hwnd, wDC)
        win32gui.DeleteObject(dataBitMap.GetHandle())

        # drop the alpha channel, or cv.matchTemplate() will throw an error like:
        #   error: (-215:Assertion failed) (depth == CV_8U || depth == CV_32F) && type == _templ.type() 
        #   && _img.dims() <= 2 in function 'cv::matchTemplate'
        img = img[...,:3]

        # make image C_CONTIGUOUS to avoid errors that look like:
        #   File ... in draw_rectangles
        #   TypeError: an integer is required (got type tuple)
        # see the discussion here:
        # https://github.com/opencv/opencv/issues/14866#issuecomment-580207109
        img = np.ascontiguousarray(img)

        return img

    # find the name of the window you're interested in.
    # once you have it, update window_capture()
    # https://stackoverflow.com/questions/55547940/how-to-get-a-list-of-the-name-of-every-open-window
    @staticmethod
    def list_window_names():
        def winEnumHandler(hwnd, ctx):
            if win32gui.IsWindowVisible(hwnd):
                print(hex(hwnd), win32gui.GetWindowText(hwnd))
        win32gui.EnumWindows(winEnumHandler, None)

    # translate a pixel position on a screenshot image to a pixel position on the screen.
    # pos = (x, y)
    # WARNING: if you move the window being captured after execution is started, this will
    # return incorrect coordinates, because the window position is only calculated in
    # the __init__ constructor.
    def get_screen_position(self, pos):
        return (pos[0] + self.offset_x, pos[1] + self.offset_y)

    # threading methods

    def start(self):
        self.stopped = False
        t = Thread(target=self.run)
        t.start()

    def stop(self):
        self.stopped = True

    def run(self):
        # TODO: you can write your own time/iterations calculation to determine how fast this is
        while not self.stopped:
            # get an updated image of the game
            screenshot = self.get_screenshot()
            # lock the thread while updating the results
            self.lock.acquire()
            self.screenshot = screenshot
            self.lock.release()
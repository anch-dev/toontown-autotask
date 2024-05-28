import cv2 as cv
import numpy as np
from window_capture import WindowCapture
from apply_filter import ApplyFilter


def extract_coords(coords_info):
    coords_info = coords_info['paddleOCR0'][0]
    nums = '-.1234567890'

    coords_info = [line[-1] for line in coords_info]

    coords = {}
    for i, (coord, _) in enumerate(coords_info):
        coord = float(''.join(ch for ch in coord if ch in nums))

        if i==0:
            coords['x'] = coord
        elif i==1:
            coords['y'] = coord
        elif i==2:
            coords['z'] = coord
        elif i==3:
            coords['h'] = coord

    return coords

wincap = WindowCapture("Toontown Rewritten")
wincap.start()

coords_detector = ApplyFilter('coords-detector')

while True:
    if wincap.screenshot is None:
        continue
    screenshot = wincap.screenshot
    cv.imshow('',screenshot)

    _, coords_info = coords_detector.apply(screenshot)

    coords = extract_coords(coords_info)
    print(coords)

    key = cv.waitKey(1)
    if key == ord('q'):
        wincap.stop()
        cv.destroyAllWindows()
        break

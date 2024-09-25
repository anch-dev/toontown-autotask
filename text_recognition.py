import cv2 as cv
import numpy as np
from window_capture import WindowCapture
from apply_filter import ApplyFilter
import logging

class CoordsDetector:
    def __init__(self) -> None:
        self.detector = ApplyFilter('coord-detector-22-09')

    @staticmethod
    def _extract_coords(coords_info):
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

    def get_coords(self, screenshot):
        _, coords_info = self.detector.apply(screenshot)
        return self._extract_coords(coords_info)


if __name__ == '__main__':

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

    coords_detector = CoordsDetector()

    while True:
        if wincap.screenshot is None:
            continue
        screenshot = wincap.screenshot
        cv.imshow('',screenshot)

        coords = coords_detector.get_coords(screenshot)

        key = cv.waitKey(1)
        if key == ord('q'):
            wincap.stop()
            cv.destroyAllWindows()
            break

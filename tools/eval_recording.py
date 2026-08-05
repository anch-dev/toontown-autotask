"""Batch-run the cog detector over recorded frames (debug_frames/rec_*.png).

Usage: python eval_recording.py [out_dir]
Prints per-frame detections and writes annotated frames to out_dir
(default: rec_annotated/).
"""
import glob
import os
import sys
from collections import Counter

import cv2 as cv

from ttbot.perception.cog_detector import CogDetector, draw_detections

OUT = sys.argv[1] if len(sys.argv) > 1 else 'rec_annotated'
os.makedirs(OUT, exist_ok=True)

paths = sorted(glob.glob('debug_frames/rec_*.png'))
detector = None
det_counts = Counter()

for i, path in enumerate(paths):
    img = cv.imread(path)
    if detector is None:
        h, w = img.shape[:2]
        detector = CogDetector(w, h)
        print(f'{len(paths)} frames at {w}x{h}')
    dets, debug = detector.detect(img)
    det_counts[len(dets)] += 1
    if dets:
        summary = '; '.join(
            f'{d.dept[:7]} c={d.confidence:.2f} a={int(d.area)} '
            f'@{tuple(int(v) for v in d.bbox)}' for d in dets)
        tag_n = sum(1 for d in dets if d.tag_bbox is not None)
        print(f'{os.path.basename(path)[4:-4]}  n={len(dets)} tag={tag_n}  {summary}')
    out = draw_detections(img, list(enumerate(dets)), debug, detector)
    cv.imwrite(os.path.join(OUT, f'{i:03d}.png'), out)

print('\ndetections-per-frame histogram:', dict(sorted(det_counts.items())))
print(f'annotated frames in {OUT}/ (index order = sorted rec_ timestamps)')

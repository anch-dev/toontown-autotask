"""Run the cog detector over test_images/ and write annotated overlays.

Usage: python eval_stills.py
Outputs annotated frames + side-by-side masks to test_images_annotated/.
"""
import glob

from ttbot.paths import REPO_ROOT
import os

import cv2 as cv

from ttbot.perception.cog_detector import CogDetector, draw_detections

OUT_DIR = str(REPO_ROOT / 'eval' / 'test_images_annotated')
os.makedirs(OUT_DIR, exist_ok=True)

paths = sorted(glob.glob(str(REPO_ROOT / 'eval' / 'test_images' / '*.png')))
print(f'{len(paths)} images')

for path in paths:
    img = cv.imread(path)
    if img is None:
        print(path, 'NOT LOADABLE')
        continue
    h, w = img.shape[:2]
    detector = CogDetector(w, h)
    detections, debug = detector.detect(img)

    name = os.path.basename(path)
    print(f'\n{name}  ({w}x{h})  {len(detections)} det, {len(debug["tags"])} tags')
    for d in detections:
        print(f'  {d.dept:16s} conf={d.confidence:.2f} area={int(d.area):6d} '
              f'bbox={tuple(int(v) for v in d.bbox)} '
              f'tag={"yes" if d.tag_bbox else "no"}')

    out = draw_detections(img, list(enumerate(detections)), debug, detector)
    cv.imwrite(os.path.join(OUT_DIR, name), out)

    suit = cv.cvtColor(debug['suit_mask'], cv.COLOR_GRAY2BGR)
    tag = cv.cvtColor(debug['tag_mask'], cv.COLOR_GRAY2BGR)
    cv.imwrite(os.path.join(OUT_DIR, 'masks_' + name), cv.hconcat([suit, tag]))

print(f'\nOverlays written to {OUT_DIR}/')

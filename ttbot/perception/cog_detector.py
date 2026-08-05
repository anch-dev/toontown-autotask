"""Real-time cog detection for Toontown Rewritten -- nametag-first.

Detection strategy:
  1. PRIMARY -- nametag. Every cog renders a white rounded-rect panel with
     three lines of BLACK text above its head (toon names are colored text,
     shop signs are blue cursive, so black ink is the cog signature). Tags
     are screen-facing, fixed shape, constant world size (pixel height ~
     distance), and unlike the body they are never half-hidden behind props.
  2. CONFIRM + LOCALISE -- suit color. Below a verified tag we look for dark
     suit-colored pixels (per-department HSV bands measured from real
     screenshots) to boost confidence, classify the department, and find the
     body/feet position for ground-space localisation.
  3. SAFETY NET -- a very large suit blob at close range triggers on its own,
     because a near cog's tag can slide off the top of the screen.

Run:  python cog_detector.py   (with the game open)
Keys: q quit | 1 detections | 2 suit mask | 3 nametag mask | s save frame | r toggle recording
"""

import os
import time

import cv2 as cv
import numpy as np

from ttbot.capture.dxcam_capture import DXCamCapture

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

# Suit HSV bands measured from real TTR screenshots. Sellbot suits render
# dark brown-red in game (NOT the magenta SuitDNA tint) -> shared band with
# Bossbot. Suits are dark (V<=120 for browns); scenery in the same hues
# (walls, fences, trunks) is bright.
DEPT_HSV_RANGES = {
    #                     (H lo, S lo, V lo)  (H hi, S hi, V hi)
    'Sellbot/Bossbot':  [((0,   45, 25), (25,  255, 120)),
                         ((170, 45, 25), (179, 255, 120))],   # red hue wraps
    'Lawbot':           [((98,  42, 30), (135, 150, 230))],
    'Cashbot':          [((52,  45, 25), (71,  170, 120))],
}

# Nametag panel: white-ish, black ink. (User runs 90% nametag opacity, so
# panels stay near-white over any background; thresholds assume that.)
# The white mask also catches bright scenery (roads, walls, sky), and panels
# can bridge into it through antialiased border pixels -- so the mask is
# eroded before contouring to cut those hairline bridges (see find_cog_tags).
TAG_WHITE_LO = (0, 0, 160)       # S <= 80, V >= 160
TAG_WHITE_HI = (179, 80, 255)
TAG_ERODE_ITERS = 1              # kernel3 erosions to disconnect bridges
TAG_PAD = 3                      # re-expand eroded bbox to true panel size
TAG_COMP_MAX_W = 320             # white components bigger than this are
TAG_COMP_MAX_H = 200             # background sheets, never panel fragments
TAG_CLUSTER_GAP = 6              # fragments within this many px merge into one panel
TAG_W_RANGE = (38, 280)
TAG_H_RANGE = (14, 130)          # coordinate bubble is ~200px tall -> excluded
TAG_ASPECT_RANGE = (1.4, 4.2)    # 3-line panels are wide (w/h ~1.5-3.2);
                                 # windows are square/tall, merged rows wider
TAG_FILL_RANGE = (0.45, 0.97)    # white fraction of the bbox: text holes keep
                                 # real panels below ~0.9; a perfectly solid
                                 # white rect (window, ledge) is not a tag
TAG_INK_RANGE = (0.035, 0.40)    # fraction of dark desaturated pixels inside panel
                                 # (far tags have tiny antialiased text: ~0.04)
TAG_INK_V_MAX = 95               # "black text" pixel: V below this...
TAG_INK_S_MAX = 90               # ...and not a saturated color. At 90% panel
                                 # opacity black ink stays grey; colored toon
                                 # names keep their own high saturation.
TAG_EDGE_MARGIN = 12             # tags hugging the frame edge are the game's
                                 # off-screen-cog indicators -> no cog beneath them

# Body search region below a tag, in units of tag width/height. Cog and tag
# scale together with distance, so these ratios are distance-invariant.
BODY_X_PAD = 0.8                 # region half-width = (0.5 + pad) * tag_w
BODY_Y_REACH = 5.0               # region extends this many tag heights down
BODY_SUIT_FRAC_MIN = 0.03        # suit-pixel fraction that counts as "body found"
BODY_MIN_REL_AREA = 0.25         # body blob must be at least this fraction of the
                                 # tag area (a cog body dwarfs its tag; a stray
                                 # window/prop blob under a false tag does not)

# Safety net for tagless close cogs (tag scrolled off-screen)
BIG_BLOB_AREA = 6000
BIG_BLOB_ASPECT = (0.7, 3.0)
BIG_BLOB_BOTTOM_FRAC = 0.55      # must reach well into the lower half
MIN_EDGE_FRAC = 0.08             # cogs are edge-rich (lapels/tie: 0.11-0.16);
                                 # soft-shaded fences/shadows are edge-poor (<0.06)
EDGE_SOBEL_THRESH = 120
FOLIAGE_HSV_LO = (35, 80, 60)    # trunks sit under dense foliage; cogs don't
FOLIAGE_HSV_HI = (80, 255, 255)
CANOPY_FRAC_MAX = 0.25

# Confidence model
CONF_TAG = 0.55                  # verified cog nametag alone
CONF_TAG_BODY = 0.95             # nametag with suit pixels beneath it
CONF_BIG_BLOB = 0.70             # tagless close-range blob

# Screen regions to ignore, as (x0, y0, x1, y1) fractions of the frame.
# Own toon sits screen-centre; HUD corners contain dark/white UI elements.
EXCLUDE_REGIONS = [
    (0.42, 0.53, 0.58, 1.00),    # player toon torso/head (navy = Lawbot band!)
    (0.34, 0.85, 0.66, 1.00),    # player toon arms spread wider near the bottom
    (0.00, 0.84, 0.17, 1.00),    # laff meter
    (0.83, 0.84, 1.00, 1.00),    # shticker book
    (0.85, 0.00, 1.00, 0.15),    # friends button
    (0.00, 0.00, 0.11, 0.09),    # chat buttons
]

DEPT_DRAW_COLORS = {             # BGR, for the overlay
    'Sellbot/Bossbot': (60, 90, 170),
    'Lawbot':          (200, 120, 60),
    'Cashbot':         (120, 180, 60),
    'Unknown':         (128, 128, 128),
}

SAVE_DIR = 'debug_frames'


def bbox_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


class Detection:
    def __init__(self, bbox, centroid, area, dept, confidence,
                 tag_bbox=None, body_bbox=None):
        self.bbox = bbox              # (x, y, w, h) -- body if found, else tag
        self.centroid = centroid      # (x, y)
        self.area = area
        self.dept = dept
        self.confidence = confidence
        self.tag_bbox = tag_bbox      # nametag bbox or None (big-blob path)
        self.body_bbox = body_bbox    # suit blob bbox or None (tag-only)
        # Distance proxy: tag pixel height (billboard of constant world size).
        self.tag_h = tag_bbox[3] if tag_bbox else None


class CogDetector:
    def __init__(self, frame_w, frame_h):
        self.w = frame_w
        self.h = frame_h

        self.exclude_mask = np.full((frame_h, frame_w), 255, dtype=np.uint8)
        for fx0, fy0, fx1, fy1 in EXCLUDE_REGIONS:
            x0, y0 = int(fx0 * frame_w), int(fy0 * frame_h)
            x1, y1 = int(fx1 * frame_w), int(fy1 * frame_h)
            self.exclude_mask[y0:y1, x0:x1] = 0

        self.kernel3 = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
        self.kernel5 = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))

    # ------------------------------------------------------------- suit mask
    def suit_masks(self, hsv):
        """Per-department binary masks plus their union."""
        dept_masks = {}
        union = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for dept, ranges in DEPT_HSV_RANGES.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in ranges:
                mask |= cv.inRange(hsv, np.array(lo), np.array(hi))
            mask &= self.exclude_mask
            mask = cv.morphologyEx(mask, cv.MORPH_OPEN, self.kernel3)
            mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, self.kernel5, iterations=2)
            dept_masks[dept] = mask
            union |= mask
        return dept_masks, union

    # -------------------------------------------------------------- nametags
    def find_cog_tags(self, hsv):
        """Verified cog nametags -> list of (x, y, w, h)."""
        white = cv.inRange(hsv, np.array(TAG_WHITE_LO), np.array(TAG_WHITE_HI))
        white &= self.exclude_mask
        # A panel's text rows split it into thin white strips, and morphing
        # them back together would also bridge the panel's thin dark border
        # into bright scenery (roads/walls/sky are in the white mask too).
        # So: erode to cut antialiasing bridges, take connected components,
        # drop background-sized sheets, and cluster nearby small fragments
        # back into panel candidates at the bbox level.
        eroded = cv.erode(white, self.kernel3, iterations=TAG_ERODE_ITERS)
        n, _, stats, _ = cv.connectedComponentsWithStats(eroded, connectivity=8)

        boxes = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if w > TAG_COMP_MAX_W or h > TAG_COMP_MAX_H or area < 4:
                continue
            boxes.append([x, y, x + w, y + h])

        # Merge boxes closer than TAG_CLUSTER_GAP until stable
        merged = True
        while merged:
            merged = False
            out = []
            while boxes:
                b = boxes.pop()
                i = 0
                while i < len(boxes):
                    c = boxes[i]
                    if (b[0] - TAG_CLUSTER_GAP <= c[2] and c[0] - TAG_CLUSTER_GAP <= b[2]
                            and b[1] - TAG_CLUSTER_GAP <= c[3] and c[1] - TAG_CLUSTER_GAP <= b[3]):
                        b = [min(b[0], c[0]), min(b[1], c[1]),
                             max(b[2], c[2]), max(b[3], c[3])]
                        boxes.pop(i)
                        merged = True
                    else:
                        i += 1
                out.append(b)
            boxes = out

        tags = []
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        for x0, y0, x1, y1 in boxes:
            # Restore the erosion loss
            x0 = max(0, x0 - TAG_PAD)
            y0 = max(0, y0 - TAG_PAD)
            x1 = min(self.w, x1 + TAG_PAD)
            y1 = min(self.h, y1 + TAG_PAD)
            w, h = x1 - x0, y1 - y0
            if not (TAG_W_RANGE[0] <= w <= TAG_W_RANGE[1]
                    and TAG_H_RANGE[0] <= h <= TAG_H_RANGE[1]
                    and TAG_ASPECT_RANGE[0] <= w / h <= TAG_ASPECT_RANGE[1]):
                continue
            if x0 < TAG_EDGE_MARGIN or x1 > self.w - TAG_EDGE_MARGIN:
                continue      # edge-pinned indicator for an off-screen cog
            fill = np.count_nonzero(white[y0:y1, x0:x1]) / (w * h)
            if not (TAG_FILL_RANGE[0] <= fill <= TAG_FILL_RANGE[1]):
                continue
            ink = np.count_nonzero(
                (val[y0:y1, x0:x1] < TAG_INK_V_MAX)
                & (sat[y0:y1, x0:x1] < TAG_INK_S_MAX))
            ink_ratio = ink / (w * h)
            if TAG_INK_RANGE[0] <= ink_ratio <= TAG_INK_RANGE[1]:
                tags.append((x0, y0, w, h))
        return tags, white

    # ------------------------------------------------------------ body match
    def find_body(self, tag, dept_masks, union):
        """Search for suit pixels below a tag. Returns (body_bbox, dept, frac).

        The search window scales with the tag, so it is distance-invariant.
        """
        tx, ty, tw, th = tag
        cx = tx + tw // 2
        half_w = int((0.5 + BODY_X_PAD) * tw)
        x0 = max(0, cx - half_w)
        x1 = min(self.w, cx + half_w)
        y0 = ty + th
        y1 = min(self.h, y0 + int(BODY_Y_REACH * th))
        if y1 <= y0 or x1 <= x0:
            return None, 'Unknown', 0.0

        region = union[y0:y1, x0:x1]
        frac = np.count_nonzero(region) / region.size
        if frac < BODY_SUIT_FRAC_MIN:
            return None, 'Unknown', frac

        # Largest suit contour inside the window = the body
        contours, _ = cv.findContours(region, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        c = max(contours, key=cv.contourArea)
        if cv.contourArea(c) < BODY_MIN_REL_AREA * tw * th:
            return None, 'Unknown', frac
        bx, by, bw, bh = cv.boundingRect(c)
        body_bbox = (x0 + bx, y0 + by, bw, bh)

        blob = np.zeros(region.shape, dtype=np.uint8)
        cv.drawContours(blob, [c], -1, 255, -1)
        dept = max(dept_masks,
                   key=lambda d: np.count_nonzero(dept_masks[d][y0:y1, x0:x1] & blob))
        return body_bbox, dept, frac

    # ----------------------------------------------------------------- fuse
    def detect(self, frame):
        """Returns (detections, debug) where debug holds the raw masks."""
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        dept_masks, union = self.suit_masks(hsv)
        tags, tag_mask = self.find_cog_tags(hsv)

        detections = []
        claimed = np.zeros(union.shape, dtype=np.uint8)   # body areas already used

        for tag in tags:
            body_bbox, dept, _ = self.find_body(tag, dept_masks, union)
            if body_bbox is not None:
                x, y, w, h = body_bbox
                centroid = (x + w // 2, y + h // 2)
                conf = CONF_TAG_BODY
                area = w * h
                cv.rectangle(claimed, (x, y), (x + w, y + h), 255, -1)
            else:
                # Tag verified but no suit pixels beneath: cog behind an
                # obstacle, or mid-animation. Report at the tag position.
                tx, ty, tw, th = tag
                x, y, w, h = tag
                centroid = (tx + tw // 2, ty + th + th)   # just below the panel
                conf = CONF_TAG
                area = tw * th
            detections.append(Detection((x, y, w, h), centroid, area, dept,
                                        conf, tag_bbox=tag, body_bbox=body_bbox))

        # Safety net: near cog whose tag scrolled off the top of the screen.
        edges = None
        foliage = None
        contours, _ = cv.findContours(union, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv.contourArea(c)
            if area < BIG_BLOB_AREA:
                continue
            x, y, w, h = cv.boundingRect(c)
            if not (BIG_BLOB_ASPECT[0] <= h / w <= BIG_BLOB_ASPECT[1]):
                continue
            if y + h < BIG_BLOB_BOTTOM_FRAC * self.h:
                continue
            if np.count_nonzero(claimed[y:y + h, x:x + w]):
                continue      # already part of a tag-confirmed detection
            if edges is None:      # computed lazily: big blobs are rare
                gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                edges = np.abs(cv.Sobel(gray, cv.CV_32F, 1, 0, ksize=3)) > EDGE_SOBEL_THRESH
                foliage = cv.inRange(hsv, np.array(FOLIAGE_HSV_LO),
                                     np.array(FOLIAGE_HSV_HI))
            if np.count_nonzero(edges[y:y + h, x:x + w]) / (w * h) < MIN_EDGE_FRAC:
                continue      # smooth-shaded region: fence planks, shadows
            band_top = max(0, y - 2 * h)
            band = foliage[band_top:y, x:x + w]
            if band.size and np.count_nonzero(band) / band.size > CANOPY_FRAC_MAX:
                continue      # dense foliage above: tree trunk
            M = cv.moments(c)
            if M['m00'] == 0:
                continue
            centroid = (int(M['m10'] / M['m00']), int(M['m01'] / M['m00']))
            blob = np.zeros(union.shape, dtype=np.uint8)
            cv.drawContours(blob, [c], -1, 255, -1)
            dept = max(dept_masks,
                       key=lambda d: np.count_nonzero(dept_masks[d] & blob))
            detections.append(Detection((x, y, w, h), centroid, area, dept,
                                        CONF_BIG_BLOB, body_bbox=(x, y, w, h)))

        # Dedup: two tags can find the same body (e.g. a shop sign passing the
        # tag checks near a real tag). Keep the higher-confidence detection.
        detections.sort(key=lambda d: d.confidence, reverse=True)
        kept = []
        for det in detections:
            if all(bbox_iou(det.bbox, k.bbox) < 0.4 for k in kept):
                kept.append(det)
        detections = kept

        debug = {'suit_mask': union, 'tag_mask': tag_mask, 'tags': tags}
        return detections, debug


class CentroidTracker:
    """Nearest-centroid tracker so boxes get stable IDs and one-frame flickers
    (both misses and false positives) are smoothed out. Positions are EMA-
    smoothed to damp jitter."""

    MATCH_DIST = 90
    MAX_MISSED = 5
    MIN_HITS = 2      # frames seen before a track counts as confirmed
    SMOOTH = 0.5      # EMA factor for the displayed centroid

    def __init__(self):
        self.tracks = {}   # id -> {'det', 'pos', 'hits', 'missed'}
        self.next_id = 0

    def update(self, detections):
        unmatched = list(detections)
        for tid, tr in self.tracks.items():
            best, best_dist = None, self.MATCH_DIST
            for det in unmatched:
                d = np.hypot(det.centroid[0] - tr['pos'][0],
                             det.centroid[1] - tr['pos'][1])
                if d < best_dist:
                    best, best_dist = det, d
            if best is not None:
                unmatched.remove(best)
                sm = self.SMOOTH
                tr['pos'] = (sm * best.centroid[0] + (1 - sm) * tr['pos'][0],
                             sm * best.centroid[1] + (1 - sm) * tr['pos'][1])
                tr.update(det=best, hits=tr['hits'] + 1, missed=0)
            else:
                tr['missed'] += 1

        for det in unmatched:
            self.tracks[self.next_id] = {'det': det, 'pos': det.centroid,
                                         'hits': 1, 'missed': 0}
            self.next_id += 1

        self.tracks = {tid: tr for tid, tr in self.tracks.items()
                       if tr['missed'] <= self.MAX_MISSED}

    def confirmed(self):
        return [(tid, tr['det']) for tid, tr in self.tracks.items()
                if tr['hits'] >= self.MIN_HITS and tr['missed'] == 0]


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def draw_detections(frame, tracked, debug, detector):
    out = frame.copy()

    # Dim the excluded regions so it's obvious what the detector can't see
    dimmed = (out * 0.5).astype(np.uint8)
    excl = detector.exclude_mask == 0
    out[excl] = dimmed[excl]

    for tx, ty, tw, th in debug['tags']:
        cv.rectangle(out, (tx, ty), (tx + tw, ty + th), (0, 255, 255), 2)

    for tid, det in tracked:
        color = DEPT_DRAW_COLORS[det.dept]
        x, y, w, h = det.bbox
        if det.body_bbox is None:
            # Tag with no body beneath: cog is occluded or off-view. Draw
            # thin + grey so it reads as a caution, not a sighting.
            cv.rectangle(out, (x, y), (x + w, y + h), (160, 160, 160), 1)
            label = f"#{tid} occluded {det.confidence:.2f}"
            cv.putText(out, label, (x, max(y - 6, 12)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)
            continue
        thickness = 3 if det.confidence >= CONF_TAG_BODY else 2
        cv.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        cv.circle(out, det.centroid, 3, color, -1)
        label = f"#{tid} {det.dept} {det.confidence:.2f}"
        if det.tag_h:
            label += f" d~{det.tag_h}"
        cv.putText(out, label, (x, max(y - 6, 12)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv.putText(out, label, (x, max(y - 6, 12)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return out


def main():
    wincap = DXCamCapture('Toontown Rewritten')
    frame = wincap.get_screenshot()
    h, w = frame.shape[:2]
    print(f'Capturing {w}x{h}')

    detector = CogDetector(w, h)
    tracker = CentroidTracker()

    os.makedirs(SAVE_DIR, exist_ok=True)
    view_mode = 1
    recording = False
    frame_idx = 0
    fps = 0.0
    last = time.perf_counter()

    print('Keys: q quit | 1 detections | 2 suit mask | 3 nametag mask | '
          's save frame | r toggle recording')

    while True:
        frame = wincap.get_screenshot()
        frame_idx += 1

        detections, debug = detector.detect(frame)
        tracker.update(detections)
        tracked = tracker.confirmed()

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
        last = now

        if view_mode == 2:
            out = cv.cvtColor(debug['suit_mask'], cv.COLOR_GRAY2BGR)
        elif view_mode == 3:
            out = cv.cvtColor(debug['tag_mask'], cv.COLOR_GRAY2BGR)
        else:
            out = draw_detections(frame, tracked, debug, detector)

        status = f'FPS {fps:4.1f}  cogs {len(tracked)}'
        if recording:
            status += '  REC'
        cv.putText(out, status, (10, h - 12),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv.putText(out, status, (10, h - 12),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        cv.imshow('cog detector', out)

        if recording and frame_idx % 10 == 0:
            cv.imwrite(f'{SAVE_DIR}/rec_{int(time.time() * 1000)}.png', frame)

        key = cv.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key in (ord('1'), ord('2'), ord('3')):
            view_mode = int(chr(key))
        elif key == ord('s'):
            stamp = int(time.time() * 1000)
            cv.imwrite(f'{SAVE_DIR}/frame_{stamp}.png', frame)
            cv.imwrite(f'{SAVE_DIR}/overlay_{stamp}.png', out)
            print(f'Saved frame_{stamp}.png')
        elif key == ord('r'):
            recording = not recording
            print(f'Recording: {recording}')

    cv.destroyAllWindows()


if __name__ == '__main__':
    main()

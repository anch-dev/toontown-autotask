"""Auto-label cog nametags in recorded frames -> training data.

Detection is a GLOBAL multi-scale template sweep anchored on the word
"Level": every cog nametag contains it, and nothing else in TTC street
scenes does (toon tags are colored text without it, shop signs are cursive).
One small strip template per scale finds all tags regardless of name --
recall no longer depends on the HSV color detector, which missed visible
tags on ~half the recorded frames (thresholds tuned on 12 old-opacity
screenshots, plus hard EXCLUDE_REGIONS and edge margins).

Pipeline per frame:
  1. SWEEP    -- 'Level' strip x 18 scales over the whole frame,
                 per-scale threshold, centre-distance NMS -> candidates.
  2. IDENTIFY -- per candidate ROI, match all 32 cog templates
                 (TM_CCOEFF_NORMED); re-rank the plausible ones by the NAME
                 band alone (same-dept templates share 2 of 3 lines, and a
                 narrower template dodges part of the name-line mismatch
                 under TM normalization -- 'Loan Shark' outscored 'Short
                 Change' on the latter's own tag until the name band, which
                 reverses it decisively). Tags under 30 px are never
                 identity-labeled: QC showed coin-flip results down there.
  3. LEVEL    -- rematch the winner's bottom band across its 5 valid levels
                 (whole-tag rematch margins are ~0.001: pure digit noise).
  4. BODY     -- HSV suit masks attach a body bbox (annotation only; never
                 gates detection).

Off-screen-cog indicators (TTR pins a real tag at the frame edge when the
cog itself is off-view) are flagged and excluded from training labels.

Outputs are rendered INCREMENTALLY, per frame as it is processed:
  labels.jsonl           one JSON line per frame (streamed)
  labels.json            full dict, written at the end
  yolo/<frame>.txt       YOLO boxes for accepted detections + classes.txt
  annotated/<frame>.png  QC overlay (green accepted / orange unknown /
                         grey edge-indicator)
  crops/<class>/         accepted tag crops (+ tag+body cog crops)

Run:  python label_nametags.py --frames debug_frames
"""

import argparse
import json
import os
import time

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ttbot.perception.cog_detector import CogDetector
from ttbot.perception.generate_nametags import COGS, FONT_PATH, H_STRETCH, render_nametag

# ------------------------------------------------------------------ sweep
SWEEP_HEIGHTS = [20, 22, 25, 28, 31, 35, 39, 43, 48, 54,
                 60, 67, 75, 84, 94, 105, 117, 130]
SWEEP_THRESH_SMALL = 0.68   # tag height < 30: tiny strips correlate with any
SWEEP_THRESH = 0.62         # busy texture, so they must clear a higher bar
NMS_FRAC = 0.7              # min centre distance between hits, in tag heights

# --------------------------------------------------------------- identify
SCORE_MIN = 0.52          # full-tag score: correct templates hit 0.58-0.79
FULL_FLOOR = 0.45         # full-tag score to even be considered a candidate
NAME_BAND = 0.36          # top fraction of the tag holding the name line
BAND_MIN = 0.55           # name-band score the winner must reach
BAND_MARGIN_MIN = 0.05    # winner's name-band lead over the runner-up
MIN_ID_HEIGHT = 30        # below this, identification is a coin flip
ROI_MARGIN = 10           # px context around the candidate
MAX_ASPECT = 3.4          # widest template w/h ('Ambulance Chaser'): the ROI
                          # must fit it or wide names silently lose the argmax
SCALE_SPAN = 6            # template height sweep around the anchor scale
LEVEL_BAND = 0.36         # bottom fraction of the tag holding the level line
LEVEL_MARGIN_MIN = 0.008  # below this the digit is a guess -> level = None
# Off-screen-cog indicators: TTR clamps a real tag render just inside the
# border nearest the off-view cog (orange arrow beneath). Measured on the
# 818-frame recording at 800x600: bottom-pinned tags sit at EXACTLY 30 px
# inset (566/567), side-pinned at 10-20 px. 73% of naive accepts were these.
IND_SIDE_MAX = 24         # matched bbox within this of L/R border
IND_BOTTOM_INSET = 30     # exact bottom inset of pinned tags (resolution-
IND_BOTTOM_TOL = 4        # dependent; measured at 800x600) +/- tolerance
DEDUP_IOU = 0.4

ALL_COGS = [(name, dept, tier)
            for dept, names in COGS.items()
            for tier, name in enumerate(names, start=1)]
CLASS_NAMES = [name for name, _, _ in ALL_COGS]

_template_cache = {}


# ---------------------------------------------------------------------------
# 'Level' anchor strip
# ---------------------------------------------------------------------------

def _build_level_anchor():
    """Strip template of the word 'Level' + its geometry inside a tag.

    Returns (strip48, master_h, y_frac, cx_off): y_frac = strip top as a
    fraction of tag height; cx_off = panel-centre x offset from the strip's
    left edge, per unit tag height. Both measured by locating the strip
    inside an actual rendered tag, so they track the layout constants.
    """
    font = ImageFont.truetype(FONT_PATH, 48)
    bbox = font.getbbox('Level')
    pad = 10
    img = Image.new('L', (bbox[2] - bbox[0] + 2 * pad,
                          bbox[3] - bbox[1] + 2 * pad), 255)
    ImageDraw.Draw(img).text((pad - bbox[0], pad - bbox[1]),
                             'Level', font=font, fill=0)
    img = img.resize((round(img.width * H_STRETCH), img.height), Image.LANCZOS)
    strip48 = np.array(img)

    master = render_nametag('Flunky', 'Bossbot', 5)
    flat = Image.alpha_composite(
        Image.new('RGBA', master.size, (255,) * 4), master).convert('L')
    mg = np.array(flat)
    res = cv.matchTemplate(mg, strip48, cv.TM_CCOEFF_NORMED)
    _, _, _, (lx, ly) = cv.minMaxLoc(res)
    master_h = mg.shape[0]
    return strip48, master_h, ly / master_h, (mg.shape[1] / 2 - lx) / master_h


STRIP48, MASTER_H, Y_FRAC, CX_OFF = _build_level_anchor()
_strip_cache = {}


def level_strip(tag_h):
    if tag_h not in _strip_cache:
        s = tag_h / MASTER_H
        _strip_cache[tag_h] = cv.resize(
            STRIP48, (max(1, round(STRIP48.shape[1] * s)),
                      max(1, round(STRIP48.shape[0] * s))),
            interpolation=cv.INTER_AREA)
    return _strip_cache[tag_h]


def sweep_frame(gray):
    """Global 'Level' sweep -> NMS'd candidates [(score, cx, y0, tag_h)]."""
    hits = []
    for th in SWEEP_HEIGHTS:
        tpl = level_strip(th)
        res = cv.matchTemplate(gray, tpl, cv.TM_CCOEFF_NORMED)
        thresh = SWEEP_THRESH_SMALL if th < 30 else SWEEP_THRESH
        ys, xs = np.where(res >= thresh)
        for y, x in zip(ys.tolist(), xs.tolist()):
            hits.append((float(res[y, x]), x, y, th))
    hits.sort(reverse=True)
    kept = []
    for s, x, y, th in hits:
        if all(abs(x - kx) > NMS_FRAC * max(th, kth)
               or abs(y - ky) > NMS_FRAC * max(th, kth)
               for _, kx, ky, kth in kept):
            kept.append((s, x, y, th))
    return [(s, x + CX_OFF * th, y - Y_FRAC * th, th) for s, x, y, th in kept]


# ---------------------------------------------------------------------------
# Identification (name-band re-ranked template matching)
# ---------------------------------------------------------------------------

def template_gray(name, dept, level, height):
    """Flattened grayscale template at the given panel height (cached)."""
    key = (name, level, height)
    if key not in _template_cache:
        mkey = (name, level)
        if mkey not in _template_cache:
            _template_cache[mkey] = render_nametag(name, dept, level)
        master = _template_cache[mkey]
        w = max(1, round(master.width * height / master.height))
        tag = master.resize((w, height), Image.LANCZOS)
        flat = Image.alpha_composite(
            Image.new('RGBA', tag.size, (255, 255, 255, 255)), tag).convert('L')
        _template_cache[key] = np.array(flat)
    return _template_cache[key]


def best_in_roi(roi_gray, name, dept, level, tag_h):
    """Best (score, x, y, w, h) for one cog template across the scale sweep."""
    best = (-1.0, 0, 0, 0, 0)
    for h in range(max(12, tag_h - SCALE_SPAN), tag_h + SCALE_SPAN + 1, 2):
        tpl = template_gray(name, dept, level, h)
        th, tw = tpl.shape
        if th >= roi_gray.shape[0] or tw >= roi_gray.shape[1]:
            continue
        res = cv.matchTemplate(roi_gray, tpl, cv.TM_CCOEFF_NORMED)
        _, mx, _, (x, y) = cv.minMaxLoc(res)
        if mx > best[0]:
            best = (float(mx), x, y, tw, th)
    return best


def read_level(frame_gray, name, dept, tier, match_bbox):
    """Match only the tag's bottom band per level; digits are too small to
    move a whole-tag score."""
    mx, my, mw, mh = match_bbox
    band_h = max(8, round(mh * LEVEL_BAND))
    y0 = max(0, my + mh - band_h - 4)
    y1 = min(frame_gray.shape[0], my + mh + 4)
    x0 = max(0, mx - 4)
    x1 = min(frame_gray.shape[1], mx + mw + 4)
    band = frame_gray[y0:y1, x0:x1]

    scores = []
    for lv in range(tier, tier + 5):
        tpl = template_gray(name, dept, lv, mh)
        strip = tpl[tpl.shape[0] - band_h:, :]
        if strip.shape[0] >= band.shape[0] or strip.shape[1] >= band.shape[1]:
            continue
        res = cv.matchTemplate(band, strip, cv.TM_CCOEFF_NORMED)
        scores.append((float(res.max()), lv))
    if len(scores) < 2:
        return None, 0.0
    scores.sort(reverse=True)
    margin = scores[0][0] - scores[1][0]
    if margin < LEVEL_MARGIN_MIN:
        return None, margin
    return scores[0][1], margin


def identify_candidate(frame_gray, cx, y0, tag_h, sweep_score):
    """Run the 32-name argmax + level pass on one sweep candidate."""
    fh, fw = frame_gray.shape
    half_w = round(MAX_ASPECT * (tag_h + 4) / 2) + ROI_MARGIN
    rx0 = max(0, round(cx - half_w))
    rx1 = min(fw, round(cx + half_w))
    ry0 = max(0, round(y0) - ROI_MARGIN)
    ry1 = min(fh, round(y0 + tag_h) + ROI_MARGIN)
    roi = frame_gray[ry0:ry1, rx0:rx1]

    scored = []
    for name, dept, tier in ALL_COGS:
        s = best_in_roi(roi, name, dept, tier + 2, tag_h)  # mid-level digit
        scored.append((s[0], name, dept, tier, s))
    scored.sort(reverse=True)

    band_ranked = []
    for score, name, dept, tier, s in scored:
        if score < FULL_FLOOR:
            break
        tpl = template_gray(name, dept, tier + 2, s[4])
        strip = tpl[:round(tpl.shape[0] * NAME_BAND), :]
        if strip.shape[0] >= roi.shape[0] or strip.shape[1] >= roi.shape[1]:
            continue
        bs = float(cv.matchTemplate(roi, strip, cv.TM_CCOEFF_NORMED).max())
        band_ranked.append((bs, score, name, dept, tier, s))
    band_ranked.sort(reverse=True)

    if band_ranked:
        band_score, score, name, dept, tier, match = band_ranked[0]
        band_margin = (band_score - band_ranked[1][0]
                       if len(band_ranked) > 1 else band_score)
        accepted = (tag_h >= MIN_ID_HEIGHT
                    and score >= SCORE_MIN and band_score >= BAND_MIN
                    and band_margin >= BAND_MARGIN_MIN)
    else:
        score, name, dept, tier, match = scored[0]
        band_score, band_margin, accepted = 0.0, 0.0, False

    _, mx, my, mw, mh = match
    mbox = [rx0 + mx, ry0 + my, mw, mh]
    bottom_inset = fh - (mbox[1] + mbox[3])
    edge = (mbox[0] <= IND_SIDE_MAX
            or mbox[0] + mbox[2] >= fw - IND_SIDE_MAX
            or abs(bottom_inset - IND_BOTTOM_INSET) <= IND_BOTTOM_TOL)
    if edge:
        accepted = False

    level, level_margin = None, 0.0
    if accepted:
        level, level_margin = read_level(frame_gray, name, dept, tier, mbox)
    return {
        'name': name, 'dept': dept, 'level': level,
        'sweep_score': round(sweep_score, 4),
        'score': round(score, 4),
        'band_score': round(band_score, 4),
        'band_margin': round(band_margin, 4),
        'level_margin': round(level_margin, 4),
        'edge_indicator': bool(edge),
        'accepted': bool(accepted),
        'match_bbox': mbox,
        'tag_h': tag_h,
    }


# ---------------------------------------------------------------------------
# Incremental output rendering
# ---------------------------------------------------------------------------

def slug(name, dept):
    return f"{dept.lower()}_{name.lower().replace(' ', '-').replace('&', 'and')}"


def render_frame_outputs(out_dir, base, frame, results):
    fh, fw = frame.shape[:2]
    overlay = frame.copy()
    yolo_lines = []
    for i, r in enumerate(results):
        bx, by, bw, bh = r['match_bbox']
        if r['edge_indicator']:
            color, label = (160, 160, 160), f"edge ({r['name']}?)"
        elif r['accepted']:
            color = (0, 200, 0)
            label = f"{r['name']} L{r['level']} {r['band_score']:.2f}"
            cls = CLASS_NAMES.index(r['name'])
            yolo_lines.append(
                f'{cls} {(bx + bw / 2) / fw:.6f} {(by + bh / 2) / fh:.6f} '
                f'{bw / fw:.6f} {bh / fh:.6f}')
            cdir = os.path.join(out_dir, 'crops', slug(r['name'], r['dept']))
            os.makedirs(cdir, exist_ok=True)
            pad = 3
            tag = frame[max(0, by - pad):by + bh + pad,
                        max(0, bx - pad):bx + bw + pad]
            cv.imwrite(os.path.join(cdir, f'{base}_{i}_tag.png'), tag)
            if r['body_bbox']:
                x2, y2, w2, h2 = r['body_bbox']
                ux0, uy0 = min(bx, x2), min(by, y2)
                ux1, uy1 = max(bx + bw, x2 + w2), max(by + bh, y2 + h2)
                cog = frame[max(0, uy0 - pad):uy1 + pad,
                            max(0, ux0 - pad):ux1 + pad]
                cv.imwrite(os.path.join(cdir, f'{base}_{i}_cog.png'), cog)
        else:
            color, label = (0, 165, 255), f"unknown {r['score']:.2f}"
        cv.rectangle(overlay, (bx, by), (bx + bw, by + bh), color, 2)
        if r.get('body_bbox'):
            x2, y2, w2, h2 = r['body_bbox']
            cv.rectangle(overlay, (x2, y2), (x2 + w2, y2 + h2), color, 1)
        ty = by - 6 if by > 20 else by + bh + 14
        cv.putText(overlay, label, (bx, ty), cv.FONT_HERSHEY_SIMPLEX,
                   0.5, (0, 0, 0), 3)
        cv.putText(overlay, label, (bx, ty), cv.FONT_HERSHEY_SIMPLEX,
                   0.5, color, 1)

    with open(os.path.join(out_dir, 'yolo', base + '.txt'), 'w') as f:
        f.write('\n'.join(yolo_lines) + ('\n' if yolo_lines else ''))
    cv.imwrite(os.path.join(out_dir, 'annotated', base + '.png'), overlay)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--frames', default='debug_frames')
    ap.add_argument('--out', default='labels_out')
    ap.add_argument('--limit', type=int, default=0,
                    help='process only the first N frames (0 = all)')
    ap.add_argument('--skip', type=int, default=0,
                    help='skip the first N frames')
    args = ap.parse_args()

    paths = sorted(
        os.path.join(args.frames, f) for f in os.listdir(args.frames)
        if f.lower().endswith('.png'))
    if args.skip:
        paths = paths[args.skip:]
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        raise SystemExit(f'no .png frames in {args.frames}')

    os.makedirs(os.path.join(args.out, 'yolo'), exist_ok=True)
    os.makedirs(os.path.join(args.out, 'annotated'), exist_ok=True)
    os.makedirs(os.path.join(args.out, 'crops'), exist_ok=True)
    with open(os.path.join(args.out, 'yolo', 'classes.txt'), 'w') as f:
        f.write('\n'.join(CLASS_NAMES) + '\n')

    detector = None
    all_labels = {}
    n_acc = n_unk = n_edge = 0
    t0 = time.perf_counter()
    jsonl = open(os.path.join(args.out, 'labels.jsonl'), 'w')

    for idx, p in enumerate(paths, 1):
        frame = cv.imread(p)
        if detector is None or frame.shape[:2] != (detector.h, detector.w):
            detector = CogDetector(frame.shape[1], frame.shape[0])
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        dept_masks, union = detector.suit_masks(hsv)

        results = []
        for s, cx, y0, th in sweep_frame(gray):
            r = identify_candidate(gray, cx, y0, th, s)
            if any(bbox_iou(r['match_bbox'], q['match_bbox']) > DEDUP_IOU
                   for q in results):
                continue
            body_bbox, _, _ = detector.find_body(tuple(r['match_bbox']),
                                                 dept_masks, union)
            r['body_bbox'] = list(body_bbox) if body_bbox else None
            results.append(r)

        for r in results:
            if r['edge_indicator']:
                n_edge += 1
            elif r['accepted']:
                n_acc += 1
            else:
                n_unk += 1

        base = os.path.splitext(os.path.basename(p))[0]
        all_labels[os.path.basename(p)] = results
        render_frame_outputs(args.out, base, frame, results)
        jsonl.write(json.dumps({os.path.basename(p): results}, default=int) + '\n')
        jsonl.flush()

        if idx % 25 == 0 or idx == len(paths):
            rate = idx / (time.perf_counter() - t0)
            eta = (len(paths) - idx) / rate
            print(f'[{idx}/{len(paths)}] acc={n_acc} unk={n_unk} '
                  f'edge={n_edge}  {rate:.1f} f/s  ETA {eta / 60:.1f} min',
                  flush=True)

    jsonl.close()
    with open(os.path.join(args.out, 'labels.json'), 'w') as f:
        json.dump(all_labels, f, indent=1, default=int)
    print(f'\n{len(paths)} frames -> {n_acc} accepted, {n_unk} unknown, '
          f'{n_edge} edge-indicators. Review {args.out}/annotated/')


def bbox_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


if __name__ == '__main__':
    main()

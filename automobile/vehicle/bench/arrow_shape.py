"""Read the bend of a white arrow inside a detected blue traffic sign."""
import cv2
import numpy as np


def read_bend(image, box):
    x, y, w, h = box
    crop = image[max(0, y):y+h, max(0, x):x+w]
    if min(crop.shape[:2]) < 20:
        return None
    small = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    blue, _, red = cv2.split(small)
    mask = ((blue - red) > 0.20 * (blue + red + 1)).astype(np.uint8)
    outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not outlines:
        return None
    hull = cv2.convexHull(max(outlines, key=cv2.contourArea))
    _, dy, dw, dh = cv2.boundingRect(hull)
    if dw < 24 or dh < 26 or cv2.contourArea(hull) < 0.34 * mask.size:
        return None
    # A usable row has blue on both sides of the white glyph, even at the image edge.
    inside = np.zeros_like(mask)
    cv2.drawContours(inside, [hull], -1, 1, cv2.FILLED)
    glyph = (1 - mask) * inside
    rows = []
    for row in range(dy, dy + dh):
        changes = np.diff(np.pad(glyph[row].astype(int), 1))
        gaps = [(lo, hi) for lo, hi in zip(np.where(changes == 1)[0], np.where(changes == -1)[0])
                if 0 < lo < hi < 48 and mask[row, lo-1] and mask[row, hi] and hi-lo >= 2]
        if gaps:
            lo, hi = max(gaps, key=lambda pair: pair[1] - pair[0])
            rows.append(((row-dy)/dh, (lo+hi)/2, hi-lo))
    stem = [(x, w) for y, x, w in rows if .54 <= y <= .77]
    head = [(x, w) for y, x, w in rows if .20 <= y <= .53]
    if len(stem) < 4 or len(head) < 3:
        return None
    stem_x, stem_w = np.median(stem, axis=0)
    wide = [x-stem_x for x, w in head if w >= max(1.55*stem_w, .34*dw)]
    if len(wide) >= 3:
        shift = float(np.median(wide)) / dw
        if abs(shift) >= .105:
            return "right" if shift > 0 else "left"
    return None


def check_turn_detections(image, detections):
    for detection in detections:
        if detection["name"] in ("left", "right"):
            detection["model_name"] = detection["name"]
            bend = read_bend(image, detection["box"])
            detection["bend"] = bend
            if bend:
                detection["name"] = bend
    return detections

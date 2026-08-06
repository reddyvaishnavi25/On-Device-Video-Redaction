"""Gaussian blur compositing for detected boxes — no tracker yet (Phase 1.1 baseline)."""

import cv2


def blur_boxes(frame, boxes, margin: float = 0.15):
    """Blurs each (x, y, w, h, score) box region in-place and returns the frame.

    A small margin is added around each box so blur fully covers the face
    even if the detector's box is slightly tight.
    """
    h, w = frame.shape[:2]
    for x, y, bw, bh, _score in boxes:
        mx, my = int(bw * margin), int(bh * margin)
        x0 = max(x - mx, 0)
        y0 = max(y - my, 0)
        x1 = min(x + bw + mx, w)
        y1 = min(y + bh + my, h)
        if x1 <= x0 or y1 <= y0:
            continue
        roi = frame[y0:y1, x0:x1]
        k = max(15, (min(roi.shape[:2]) // 2) | 1)  # odd kernel size, scales with box size
        frame[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)
    return frame

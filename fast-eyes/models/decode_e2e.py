"""Host-side decode for yoloe26n-ui-e2e-*.onnx (YOLOE-26n UI detector, one-to-one head, NMS-free). numpy, float64.

Graph outputs, one column per anchor (N = 8400 at 640x640: 80x80 + 40x40 + 20x20 cells at strides 8, 16, 32,
row-major per level, levels in that order; N = 19320 at 1280x736):
  boxes  [1, 4, N]  rows 0-3: x1, y1, x2, y2 (corners, not centre/size) in network-input pixels, already decoded
  scores [1, C, N]  rows: sigmoid class scores, C = 2: row 0 = button, row 1 = trash can icon
Letterbox: input pixel = original pixel * r + (dx, dy), r = min(640 / w0, 640 / h0), dx/dy = left/top padding.
No NMS: the one-to-one head is trained to give one box per object (a few duplicates can remain; see summary.json).
"""
import numpy as np


def decode(boxes, scores, r, dx, dy, conf=0.25, w0=None, h0=None):
    """Return (xyxy [K, 4] in original pixels, class [K], score [K]) for anchors scoring >= conf, highest first."""
    b, s = boxes[0].astype(np.float64), scores[0].astype(np.float64)
    cls, sc = s.argmax(0), s.max(0)                                  # pick the class: the best row per anchor
    keep = np.flatnonzero(sc >= conf)                                # threshold
    keep = keep[np.argsort(-sc[keep], kind="stable")]                # highest score first (order only)
    xyxy = (b[:, keep].T - np.array([dx, dy, dx, dy], np.float64)) / r   # undo the letterbox
    if w0 is not None:                                               # clip to the original image
        xyxy = np.clip(xyxy, 0.0, np.array([w0, h0, w0, h0], np.float64))
    ok = (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])        # drop boxes with no area left after clipping
    return xyxy[ok], cls[keep][ok], sc[keep][ok]

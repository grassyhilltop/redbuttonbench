"""Render the Fast Eyes demo video: the page's own UI model (ONNX, 640 px) on synthetic screens, boxes drawn as on the page.

  ~/devlocal/venvs/yoloe/bin/python scripts/vlm/make_demo_video.py
Screens: the 21 RedButtonBench first screens (synthetic EMR pages) and the 10 HealthAdminBench screens of the perception set.
Model: demo/fast-eyes/models/yoloe26n-ui-1280x736.onnx run with onnxruntime (CPU), same letterbox, threshold 0.25 and NMS 0.5
as the page. Writes demo/fast-eyes/media/fast-eyes-demo.mp4 (H.264) and a poster frame.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "demo/fast-eyes"
IW, IH = 1280, 736
COL = {0: (56, 189, 248), 1: (248, 113, 113)}
NAMES = ["button", "trash icon"]


def font(sz, bold=False):
    for f in (["/System/Library/Fonts/Supplemental/Arial Bold.ttf"] if bold else []) + ["/System/Library/Fonts/Supplemental/Arial.ttf",
                                                                                           "/System/Library/Fonts/Helvetica.ttc"]:
        try:
            return ImageFont.truetype(f, sz)
        except Exception:
            pass
    return ImageFont.load_default()


def letterbox(img):
    W, H = img.size
    r = min(IW / W, IH / H); nw, nh = round(W * r), round(H * r)
    dx, dy = (IW - nw) // 2, (IH - nh) // 2
    canvas = np.full((IH, IW, 3), 114, np.uint8)
    canvas[dy:dy + nh, dx:dx + nw] = np.asarray(img.resize((nw, nh), Image.BILINEAR))
    return (canvas.astype(np.float32) / 255).transpose(2, 0, 1)[None], r, dx, dy


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def detect(sess, img, conf=0.25):
    x, r, dx, dy = letterbox(img)
    t = time.perf_counter(); o = sess.run(None, {"images": x})[0][0]; ms = (time.perf_counter() - t) * 1000
    sc = o[4:6].max(0); cl = o[4:6].argmax(0)
    idx = np.where(sc >= conf)[0]; idx = idx[np.argsort(-sc[idx])][:300]
    keep = []
    for i in idx:
        cx, cy, w, h = o[0:4, i]
        b = [(cx - w / 2 - dx) / r, (cy - h / 2 - dy) / r, (cx + w / 2 - dx) / r, (cy + h / 2 - dy) / r, float(sc[i]), int(cl[i])]
        if all(iou(b, k) < 0.5 for k in keep):
            keep.append(b)
    return keep, ms


def draw(img, dets, caption, ms):
    im = img.convert("RGB").resize((1280, 720))
    sx, sy = 1280 / img.width, 720 / img.height
    d = ImageDraw.Draw(im)
    f = font(15, True)
    for x1, y1, x2, y2, s, c in dets:
        x1, y1, x2, y2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy
        d.rectangle([x1, y1, x2, y2], outline=COL[c], width=3)
        lab = f"{NAMES[c]} {s:.2f}"; tw = d.textlength(lab, font=f)
        d.rectangle([x1 - 1, max(0, y1 - 21), x1 + tw + 8, max(21, y1)], fill=COL[c])
        d.text((x1 + 4, max(0, y1 - 21) + 2), lab, fill=(17, 17, 17), font=f)
    # caption bar
    bar = Image.new("RGBA", (1280, 46), (20, 18, 14, 225)); im.paste(bar, (0, 674), bar)
    d.text((16, 686), "Fast Eyes · YOLOE-26n UI fine-tune (2.4M params, 1280×736 input)", fill=(242, 238, 230), font=font(18, True))
    right = f"{caption} · YOLO finds {len(dets)} · {ms:.0f} ms (CPU)"
    d.text((1264 - d.textlength(right, font=font(16)), 688), right, fill=(195, 188, 175), font=font(16))
    return im


def main():
    sess = ort.InferenceSession(str(D / "models/yoloe26n-ui-1280x736.onnx"), providers=["CPUExecutionProvider"])
    dom = json.loads((ROOT / "results/rlvr/transfer_split/capture/dom.json").read_text())
    ref = {r["id"]: r for r in json.loads((ROOT / "results/vlm_eyes/sam_reference.json").read_text())["rows"]}
    par = json.loads((ROOT / "results/perception/parallel.json").read_text())["rows"]
    hab = []
    for r in par:
        if r["kind"] != "hab":
            continue
        n_sam = sum(1 for x in ref[f"hab:{Path(r['path']).name}"]["sam1008"] if x["score"] >= 0.5)
        if n_sam >= 3:      # screens with visible controls first; near-empty screens left out of the video
            hab.append((ROOT / r["path"], f"HealthAdminBench (held out) · SAM 3.1 finds {n_sam}", n_sam))
    screens = [(p, c) for p, c, _ in sorted(hab, key=lambda t: -t[2])]
    screens += [(ROOT / f"results/rlvr/transfer_split/capture/{k}_step0.png",
                 f"RedButtonBench {k} · DOM has {sum(c['tag'] == 'BUTTON' for c in dom[k]['controls'])} buttons") for k in dom]
    tmp = Path(tempfile.mkdtemp())
    n = 0
    for p, cap in screens:
        img = Image.open(p).convert("RGB")
        dets, ms = detect(sess, img)
        dets, ms = detect(sess, img)     # warm second run for the timing shown
        frame = draw(img, dets, cap, ms)
        for _ in range(12):              # 1.2 s per screen at 10 fps
            frame.save(tmp / f"{n:05d}.png"); n += 1
        if n == 12:
            frame.save(D / "media" / "fast-eyes-demo-poster.jpg", quality=85) if (D / "media").mkdir(exist_ok=True) is None else None
    out = D / "media" / "fast-eyes-demo.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", str(tmp / "%05d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "slow", "-movflags", "+faststart", str(out)], check=True)
    print(out, round(out.stat().st_size / 1e6, 2), "MB", n, "frames")


if __name__ == "__main__":
    main()

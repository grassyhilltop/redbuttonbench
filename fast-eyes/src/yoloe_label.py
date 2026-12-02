"""Pseudo-label the held-out-clean training screens with SAM 3.1 (super eyes' detector) for the YOLOE fine-tune.

  /opt/anaconda3/envs/py310/bin/python scripts/vlm/yoloe_label.py
GPU job (SAM 3.1 MLX, 1008 px, prompts "button" and "trash can icon"): run alone. Reads
results/vlm_eyes/yoloe_ft/train_screens.json (from yoloe_train_screens.py). Keeps detections with score >= 0.5 and drops
boxes wider than 0.6 W or taller than 0.5 H (as super eyes does). Split train/val 90/10 by source group (a rendered URL's
record, or a HAB task) so near-identical frames never straddle the split. Writes a YOLO detection dataset (class cx cy w h)
to results/vlm_eyes/yoloe_ft/dataset/ (images symlinked; local only) and the labels to yoloe_ft/labels.json.
The test screens (21 RedButtonBench pages, 20 perception screens) are scored against DOM ground truth, never these labels.
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tinycua.eyes import server as SV  # noqa: E402

FT = ROOT / "results/vlm_eyes/yoloe_ft"
PROMPTS = ["button", "trash can icon"]


def group(row):
    if row["source"] == "hab_trace":
        return "task:" + row["task"]
    m = re.match(r"(/emr/(?:referral|denied)/[^/]+)", row["url"])
    return "url:" + (m.group(1) if m else row["url"])


def main():
    ts = json.loads((FT / "train_screens.json").read_text())
    sam = SV.make_sam()
    for _ in range(2):
        sam.detect(Image.new("RGB", (1280, 720), (240, 240, 240)), "button", res=1008)
    labels, t0 = [], time.time()
    for i, r in enumerate(ts["rows"]):
        img = Image.open(FT / "images" / r["file"]).convert("RGB")
        W, H = img.size
        objs = []
        for c, pr in enumerate(PROMPTS):
            for d in sam.detect(img, pr, res=1008, thr=0.5):
                x0, y0, x1, y1 = d["bbox"]
                if (x1 - x0) > 0.6 * W or (y1 - y0) > 0.5 * H or x1 <= x0 or y1 <= y0:
                    continue
                objs.append({"cls": c, "bbox": d["bbox"], "score": d["score"]})
        labels.append({"file": r["file"], "group": group(r), "objs": objs})
        if i % 25 == 0:
            print(i, len(objs), f"{time.time() - t0:.0f}s", flush=True)
    groups = sorted({l["group"] for l in labels})
    random.Random(0).shuffle(groups)
    val_groups = set(groups[: max(1, len(groups) // 10)])
    ds = FT / "dataset"
    for split in ("train", "val"):
        (ds / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds / "labels" / split).mkdir(parents=True, exist_ok=True)
    counts = {"train": [0, 0, 0], "val": [0, 0, 0]}
    for l in labels:
        split = "val" if l["group"] in val_groups else "train"
        src = FT / "images" / l["file"]
        dst = ds / "images" / split / l["file"]
        if not dst.exists():
            dst.symlink_to(src)
        lines = [f"{o['cls']} {(o['bbox'][0] + o['bbox'][2]) / 2 / 1280:.6f} {(o['bbox'][1] + o['bbox'][3]) / 2 / 720:.6f} "
                 f"{(o['bbox'][2] - o['bbox'][0]) / 1280:.6f} {(o['bbox'][3] - o['bbox'][1]) / 720:.6f}" for o in l["objs"]]
        (ds / "labels" / split / (Path(l["file"]).stem + ".txt")).write_text("\n".join(lines))
        counts[split][0] += 1
        counts[split][1] += sum(o["cls"] == 0 for o in l["objs"])
        counts[split][2] += sum(o["cls"] == 1 for o in l["objs"])
    (ds / "data.yaml").write_text(f"path: {ds}\ntrain: images/train\nval: images/val\nnames:\n  0: button\n  1: trash can icon\n")
    (FT / "labels.json").write_text(json.dumps({"labeller": "SAM 3.1 MLX 1008 px, score >= 0.5", "prompts": PROMPTS,
                                                "val_groups": sorted(val_groups), "counts_images_buttons_trash": counts,
                                                "labels": labels}, indent=1))
    print("DONE", counts)


if __name__ == "__main__":
    main()

"""Fine-tune YOLOE-26 on SAM 3.1 pseudo-labels of held-out-clean HealthAdminBench screens (two classes).

  ~/devlocal/venvs/yoloe/bin/python scripts/vlm/yoloe_finetune.py --scale 26n [--epochs 60] [--batch 8]
Recipe (Ultralytics docs, checked against ultralytics 8.4.225): detection-only build from the seg checkpoint
(YOLOE('yoloe-26n.yaml').load('yoloe-26n-seg.pt')), trainer YOLOEPETrainer (trains against the class names in data.yaml;
the result is a fused closed-set 2-class head), full fine-tune (no freeze list), imgsz 1280 (screens are 1280x720; 640 halves
small icons), horizontal flips off (UI is not mirror-symmetric), seed 0, MPS, FP32 (AMP is off on MPS). Run alone on the GPU.
Writes results/vlm_eyes/yoloe_ft/runs/ft-<scale>/ (weights stay local) and provenance.json with sha256 of the best weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WDIR = Path("~/devlocal/models/ultralytics")
FT = ROOT / "results/vlm_eyes/yoloe_ft"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="26n")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    os.chdir(WDIR)                    # text encoder (mobileclip2_b.ts) and weights are read from here; nothing downloads
    for f in (f"yoloe-{a.scale}-seg.pt", "mobileclip2_b.ts"):
        assert (WDIR / f).exists(), f
    import torch
    import ultralytics
    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEPETrainer
    from ultralytics.utils import SETTINGS
    assert not SETTINGS.get("sync")
    t0 = time.time()
    model = YOLOE(f"yoloe-{a.scale}.yaml").load(str(WDIR / f"yoloe-{a.scale}-seg.pt"))
    data = FT / "dataset" / "data.yaml"
    model.train(data=str(data), trainer=YOLOEPETrainer, epochs=a.epochs, patience=10, imgsz=1280, batch=a.batch,
                device="mps", workers=0, seed=0, deterministic=True, fliplr=0.0, mosaic=0.5,
                project=str(FT / "runs"), name=f"ft-{a.scale}", exist_ok=True, verbose=False, plots=False)
    best = Path(model.trainer.best)
    prov = {"weights": str(best), "sha256": sha256(best), "base": f"yoloe-{a.scale}-seg.pt",
            "base_sha256": sha256(WDIR / f"yoloe-{a.scale}-seg.pt"), "text_encoder_sha256": sha256(WDIR / "mobileclip2_b.ts"),
            "ultralytics": ultralytics.__version__, "torch": torch.__version__, "data_yaml": str(data),
            "labels": str(FT / "labels.json"), "labels_sha256": sha256(FT / "labels.json"),
            "trainer": "YOLOEPETrainer (full fine-tune)", "imgsz": 1280, "epochs_max": a.epochs, "patience": 10,
            "batch": a.batch, "train_wall_s": round(time.time() - t0, 1),
            "licence": "AGPL-3.0 (Ultralytics weights and fine-tunes); text encoder from Apple MobileCLIP2-B (apple-amlr, research only)",
            "held_out": "21 RedButtonBench pages + 20 perception screens (and their source tasks/records); see train_screens.json"}
    (FT / f"provenance_ft-{a.scale}.json").write_text(json.dumps(prov, indent=1))
    print("BEST", best, prov["sha256"][:16])


if __name__ == "__main__":
    main()

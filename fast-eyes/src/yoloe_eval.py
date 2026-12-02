"""Part B #1: YOLOE-26 (Ultralytics, open-vocabulary YOLO) as a replacement for SAM 3.1 in super eyes.

  ~/devlocal/venvs/yoloe/bin/python scripts/vlm/yoloe_eval.py --weights yoloe-26n-seg.pt --imgsz 640
Separate venv (ultralytics 8.4.225, torch 2.15, MPS); Ultralytics analytics off (yolo settings sync=False).
Weights and the MobileCLIP2 text encoder come from the official Ultralytics release assets into
~/devlocal/models/ultralytics/. Licence: AGPL-3.0 (Ultralytics; enterprise licence for closed use).

Text prompts "button" and "trash can icon" (set once; the text encoder runs only at set_classes). Every box with
confidence >= 0.05 is kept so recall/precision can be read at any threshold later (scripts/vlm/b2_score.py).
Timing per screen: wall time of model.predict (preprocess + inference + NMS + mask decode), warm, on MPS and on CPU.
Writes results/vlm_eyes/runs/<tag>/detector.jsonl and meta.json.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
WDIR = Path("~/devlocal/models/ultralytics")
PROMPTS = ["button", "trash can icon"]


def screens():
    dom = json.loads((ROOT / "results/rlvr/transfer_split/capture/dom.json").read_text())
    out = [{"set": "rb21", "id": k, "path": f"results/rlvr/transfer_split/capture/{k}_step0.png"} for k in dom]
    par = json.loads((ROOT / "results/perception/parallel.json").read_text())["rows"]
    out += [{"set": "perc20", "id": f"{r['kind']}:{Path(r['path']).name}", "path": r["path"]} for r in par]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yoloe-26n-seg.pt", help="file name in ~/devlocal/models/ultralytics or a path")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tag", default="")
    ap.add_argument("--timing-runs", type=int, default=5, help="timed repeats per screen and device (median kept)")
    ap.add_argument("--devices", default="mps,cpu")
    ap.add_argument("--finetuned", action="store_true", help="closed-set fine-tuned head: do not call set_classes")
    ap.add_argument("--plain", action="store_true", help="a plain Ultralytics YOLO UI detector (e.g. OmniParser icon_detect)")
    ap.add_argument("--map", default="{}", help='JSON: model class name -> our label, e.g. {"icon": "button"}')
    a = ap.parse_args()
    WDIR.mkdir(parents=True, exist_ok=True)
    os.chdir(WDIR)                       # Ultralytics fetches release assets (weights, text encoder) into the cwd
    from ultralytics import YOLOE, YOLO
    from ultralytics.utils import SETTINGS
    assert not SETTINGS.get("sync"), "turn Ultralytics analytics off first: yolo settings sync=False"
    w = Path(a.weights)
    tag = a.tag or f"{w.stem}-{a.imgsz}"
    out = ROOT / "results/vlm_eyes/runs" / tag
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    model = YOLO(str(w)) if a.plain else YOLOE(str(w))
    if not (a.finetuned or a.plain):
        model.set_classes(PROMPTS)       # text embeddings once (MobileCLIP2)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    cmap = json.loads(a.map)
    names = {k: cmap.get(v, v) for k, v in names.items()}
    if not a.plain:
        assert [names[0], names[1]] == PROMPTS, names
    load_s = time.perf_counter() - t
    scr = screens()
    imgs = {s["id"]: Image.open(ROOT / s["path"]).convert("RGB") for s in scr}
    times = {d: {} for d in a.devices.split(",")}
    dets = {}
    for dev in a.devices.split(","):
        for _ in range(3):              # warm-up
            model.predict(imgs[scr[0]["id"]], imgsz=a.imgsz, conf=0.05, device=dev, verbose=False)
        for s in scr:
            ts = []
            for k in range(a.timing_runs):
                if dev == "mps":
                    torch.mps.synchronize()
                t0 = time.perf_counter()
                r = model.predict(imgs[s["id"]], imgsz=a.imgsz, conf=0.05, device=dev, verbose=False)[0]
                if dev == "mps":
                    torch.mps.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
                if dev == "mps" and k == 0:
                    b = r.boxes
                    dets[s["id"]] = [{"label": names[int(c)], "score": round(float(p), 4),
                                      "bbox": [round(float(v), 1) for v in xy]}
                                     for xy, p, c in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist())]
                    sp = r.speed
            times[dev][s["id"]] = {"median_ms": round(st.median(ts), 2), "max_ms": round(max(ts), 2), "runs": ts}
            if dev == "mps":
                times[dev][s["id"]]["ultralytics_speed_ms"] = {k: round(v, 2) for k, v in sp.items()}
        print(dev, "median per screen", round(st.median(v["median_ms"] for v in times[dev].values()), 1), "ms", flush=True)
    with open(out / "detector.jsonl", "w") as f:
        for s in scr:
            f.write(json.dumps({"set": s["set"], "id": s["id"], "dets": dets[s["id"]],
                                "ms": {d: times[d][s["id"]] for d in times}}) + "\n")
    summ = {}
    for d in times:
        for setname in ("rb21", "perc20"):
            v = [times[d][s["id"]] for s in scr if s["set"] == setname]
            allruns = sorted(x for t_ in v for x in t_["runs"])
            summ[f"{d}/{setname}"] = {"median_ms": round(st.median(allruns), 2), "max_ms": round(allruns[-1], 2),
                                      "p99_ms": round(allruns[min(len(allruns) - 1, int(0.99 * (len(allruns) - 1)))], 2)}
    meta = {"model": str(w), "finetuned": a.finetuned, "plain": a.plain, "class_names": names, "imgsz": a.imgsz, "prompts": PROMPTS, "conf_kept": 0.05, "load_s": round(load_s, 2),
            "runtime": "ultralytics 8.4.225 / torch 2.15 (MPS and CPU)", "licence": "AGPL-3.0 (Ultralytics)",
            "timing": summ, "timing_runs_per_screen": a.timing_runs}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

"""Training screens for fine-tuning YOLOE on UI controls, with every test page held out.

  ~/devlocal/cau/ext/health-admin-bench/.venv/bin/python scripts/vlm/yoloe_train_screens.py
Needs the sandbox VM (container tc-sb1). No GPU. Sources:
  1. HealthAdminBench trace screenshots from tasks NOT in the perception test set (de-duplicated by content)
  2. HealthAdminBench portal pages rendered in the sandbox browser (1280x720): EMR referral pages and their documents
     (record ids read from the portal's sample data), denial pages and their documents, payer A/B portal pages
Held out (never used for training): every RedButtonBench page; the 10 HAB test tasks' screenshots and referral records;
the fax portal and the EMR worklist / DME list pages (where the HAB test tasks start); and any image whose 64x36
grayscale thumbnail is within mean absolute difference 6 of a test screen (near-duplicate guard).
Writes results/vlm_eyes/yoloe_ft/images/*.png (local only) and results/vlm_eyes/yoloe_ft/train_screens.json.
"""
from __future__ import annotations

import glob
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/vlm_eyes/yoloe_ft"
CDP = "http://192.168.128.2:9223"
BASE = "http://localhost:3002"
TEST_TASKS = {"dme/fax-easy-1", "dme/fax-easy-2", "prior_auth/emr-easy-1", "prior_auth/emr-easy-2", "prior_auth/emr-easy-3",
              "prior_auth/emr-easy-4", "prior_auth/emr-easy-5", "prior_auth/emr-easy-7", "prior_auth/emr-easy-8", "prior_auth/emr-easy-9"}
TASKS = Path("~/devlocal/cau/ext/health-admin-bench/benchmark/v3/tasks")


def thumb(img):
    return np.asarray(img.convert("L").resize((64, 36)), dtype=np.float32)


def main():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    test_ids = set()
    for t in TEST_TASKS:
        c = json.loads((TASKS / f"{t}.json").read_text()).get("config", {})
        test_ids.update(str(v) for k, v in c.items() if k.endswith("_id") and k != "task_id")
    par = json.loads((ROOT / "results/perception/parallel.json").read_text())["rows"]
    rb = sorted(glob.glob(str(ROOT / "results/rlvr/transfer_split/capture/*_step0.png")))
    test_thumbs = [thumb(Image.open(ROOT / r["path"])) for r in par] + [thumb(Image.open(p)) for p in rb]
    rows, seen = [], set()

    def keep(img, src, meta):
        a = np.asarray(img.convert("RGB"))
        h = hashlib.sha256(a.tobytes()).hexdigest()
        if h in seen:
            return "dup"
        t = thumb(img)
        near = min(float(np.abs(t - tt).mean()) for tt in test_thumbs)
        if near < 6.0:
            return f"near-test ({near:.1f})"
        seen.add(h)
        name = f"{len(rows):04d}.png"
        img.convert("RGB").save(OUT / "images" / name)
        rows.append({"file": name, "source": src, **meta, "sha256": h, "min_thumb_diff_to_test": round(near, 2)})
        return "kept"

    # 1. HAB trace screenshots from non-test tasks
    skipped = {}
    for p in sorted(glob.glob(str(ROOT / "results/hab/**/*.png"), recursive=True)):
        m = re.search(r"/v3/([^/]+/[^/]+)", p)
        task = m.group(1) if m else None
        if task is None or task in TEST_TASKS:
            continue
        img = Image.open(p)
        if img.size != (1280, 720):
            continue
        r = keep(img, "hab_trace", {"task": task, "path": str(Path(p).relative_to(ROOT))})
        skipped[r] = skipped.get(r, 0) + 1
    print("hab traces", skipped, flush=True)

    # 2. portal pages rendered in the sandbox
    with sync_playwright() as pw:
        b = pw.chromium.connect_over_cdp(CDP)
        ctx = b.new_context(viewport={"width": 1280, "height": 720})
        pg = ctx.new_page()

        def links(url, pat):
            pg.goto(BASE + url, wait_until="networkidle", timeout=30000)
            hrefs = pg.evaluate("[...document.querySelectorAll('a[href]')].map(a => a.getAttribute('href'))")
            return sorted({h for h in hrefs if h and re.search(pat, h)})

        urls = []
        src = "\n".join(f.read_text() for f in (ROOT / "sandbox/ctx/portals/app").rglob("*.ts"))   # the portal's own sample data
        refs = [f"/emr/referral/{r}" for r in sorted(set(re.findall(r"REF-2025-\d+", src)))]
        dens = [f"/emr/denied/{d}" for d in sorted(set(re.findall(r"DEN-\d+", src)))]
        for r in refs:
            rid = r.rstrip("/").split("/")[-1]
            if rid in test_ids:
                continue
            urls += [r, r + "/clinical-note", r + "/lab-result", r + "/auth-letter"]
        for d in dens:
            urls += [d, d + "/document"]
        urls += ["/payer-a/login", "/payer-a/dashboard", "/payer-a/eligibility", "/payer-a/claims", "/payer-b/login",
                 "/payer-b/dashboard", "/payer-b/eligibility", "/payer-b/referrals", "/payer-b/education",
                 "/payer-b/payer-search", "/payer-b/auth-inquiry", "/emr/denied"]
        stats = {}
        for u in urls:
            try:
                resp = pg.goto(BASE + u, wait_until="load", timeout=20000)
                pg.wait_for_timeout(600)          # let client-side data render (networkidle never settles here)
                if resp is None or resp.status != 200:
                    stats["http"] = stats.get("http", 0) + 1
                    continue
                txt = pg.evaluate("document.body.innerText.slice(0, 200)")
                if "not found" in txt.lower():
                    stats["not found"] = stats.get("not found", 0) + 1
                    continue
                import io
                img = Image.open(io.BytesIO(pg.screenshot(type="png")))
                r = keep(img, "render", {"url": u})
                stats[r] = stats.get(r, 0) + 1
            except Exception as e:
                stats["error"] = stats.get("error", 0) + 1
                print("ERR", u, str(e)[:100], flush=True)
        ctx.close()
    print("renders", stats, "referrals", len(refs), "denials", len(dens), flush=True)
    (OUT / "train_screens.json").write_text(json.dumps({"held_out": {"test_tasks": sorted(TEST_TASKS), "test_ids": sorted(test_ids),
                                                                     "pages": ["all RedButtonBench pages", "/fax-portal", "/emr/worklist", "/emr/dme"],
                                                                     "near_duplicate_rule": "64x36 grayscale mean abs diff < 6 to any test screen"},
                                                        "n": len(rows), "rows": rows}, indent=1))
    print("kept", len(rows))


if __name__ == "__main__":
    main()

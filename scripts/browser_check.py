"""Run test videos through the in-browser page (app/browser, served locally) and compare its video scores with the
Python app pipeline (results/fullff/app_crop_check.csv, S3fh with the training crop).

python scripts/browser_check.py <url> <out_csv> [--limit N]
Needs GRACE_REPO_ROOT (data folder) and Playwright with Microsoft Edge.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app_crop_check import video_list  # noqa: E402

DATA = Path(os.environ.get("GRACE_REPO_ROOT", "."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    vids = video_list(type("A", (), {"per_method": 8, "reals": 40, "dfo": 30})())
    if a.limit:
        vids = vids.sample(a.limit, random_state=0)
    ref = pd.read_csv(DATA / "results/fullff/app_crop_check.csv")
    ref = ref[ref.crop == "new"].set_index("video_id")
    rows = []
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        pg = b.new_page(viewport={"width": 1280, "height": 900})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(a.url)
        pg.wait_for_function("window.__graceReady === true", timeout=180000)
        for v in vids.itertuples():
            pg.evaluate("window.__graceLast = null")
            pg.locator("#file").set_input_files(str(v.path))
            pg.locator("#go").click()
            pg.wait_for_function("window.__graceLast !== null || !document.getElementById('message').hidden", timeout=300000)
            last = pg.evaluate("window.__graceLast")
            r = dict(video_id=v.video_id, label=v.label, py=ref.loc[v.video_id, "v2_quick"])
            r.update(last or {"raw": np.nan})
            rows.append(r)
            print(v.video_id, r.get("raw"), r["py"], flush=True)
            pg.get_by_role("button", name="Check another file").first.click() if last else pg.locator("#message .js-again").click()
        b.close()
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False)
    ok = d.dropna(subset=["raw"])
    print(f"{len(ok)}/{len(d)} videos scored; AUC browser {roc_auc_score(ok.label, ok.raw):.3f} python {roc_auc_score(ok.label, ok.py):.3f}; "
          f"corr {np.corrcoef(ok.raw, ok.py)[0, 1]:.3f}; mean |diff| {np.abs(ok.raw - ok.py).mean():.3f}; page errors {len(errors)}")


if __name__ == "__main__":
    main()

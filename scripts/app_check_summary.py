"""Summaries of the web-app checks for the paper and report.

python scripts/app_check_summary.py
1. results/fullff/app_crop_check.csv (from scripts/app_crop_check.py on the webui branch: 110 test videos through
   the app pipeline, old crop = margin 1.02 + seek sampling, new crop = margin 0.93 + training frame rule)
   -> results/fullff/app_crop_summary.csv: per crop and model, video AUC, share of real videos scored >= 0.65
   ("likely fake"), share of fakes scored >= 0.65.
2. Band cuts chosen on DFD (results/fullff/app_bands_dfd.json) applied to the run predictions (training crops, video
   score = mean temperature-scaled face probability) -> results/fullff/app_bands_eval.csv: per model, test set and
   band rule (fixed 0.35/0.65 or DFD cuts), the shares of real and fake videos in each verdict.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_all import resolve_runs  # noqa: E402

OUT = ROOT / "results" / "fullff"
ENGINES = {"v1_deep": "F1 (v1)", "v2_deep": "F1h-full", "v2_deep_f1": "F1-full", "v1_quick": "S3 (v1)",
           "v2_quick": "S3fh"}


def crop_summary():
    d = pd.read_csv(OUT / "app_crop_check.csv")
    rows = []
    for crop, g in d.groupby("crop"):
        for e, name in ENGINES.items():
            x = g.dropna(subset=[e])
            r, f = x[x.label == 0][e], x[x.label == 1][e]
            rows.append(dict(crop=crop, model=name, videos=len(x), real=len(r), fake=len(f),
                             auc=roc_auc_score(x.label, x[e]), real_flagged=(r >= 0.65).mean(),
                             real_likely_real=(r < 0.35).mean(), fake_flagged=(f >= 0.65).mean()))
    pd.DataFrame(rows).to_csv(OUT / "app_crop_summary.csv", index=False)


def video_scores(run, split):
    t = json.loads((run / "temperature.json").read_text())["temperature"]
    p = pd.read_csv(run / f"predictions_{split}.csv", usecols=["video_id", "label", "logit"])
    p["p"] = 1 / (1 + np.exp(-p.logit / t))
    return p.groupby(["video_id", "label"]).p.mean().reset_index()


def bands_eval():
    cuts = json.loads((OUT / "app_bands_dfd.json").read_text())
    rows = []
    for model, (lo, hi) in cuts.items():
        run = resolve_runs([model], [42])[0]
        ff = "fullff_test" if (run / "predictions_fullff_test.csv").exists() else "ffpp_test"
        for split in [ff, "dfd_test", "celebdf_test", "dfo_test"]:
            v = video_scores(run, split)
            r, f = v[v.label == 0].p, v[v.label == 1].p
            for rule, (a, b) in {"fixed": (0.35, 0.65), "dfd_cuts": (lo, hi)}.items():
                rows.append(dict(model=model, run=run.name, split=split, rule=rule, likely_real_below=a,
                                 likely_fake_from=b, real_videos=len(r), fake_videos=len(f),
                                 real_called_fake=(r >= b).mean(), real_called_real=(r < a).mean(),
                                 fake_called_fake=(f >= b).mean(), fake_called_real=(f < a).mean()))
    pd.DataFrame(rows).to_csv(OUT / "app_bands_eval.csv", index=False)


if __name__ == "__main__":
    crop_summary()
    bands_eval()
    print(pd.read_csv(OUT / "app_crop_summary.csv").round(3).to_string())
    e = pd.read_csv(OUT / "app_bands_eval.csv")
    print(e[e.model == "f1h_grace_dct_h264_full"].round(3).drop(columns=["run"]).to_string())

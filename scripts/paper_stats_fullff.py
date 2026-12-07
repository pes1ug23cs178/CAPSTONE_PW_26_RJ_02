"""Bootstrap statistics for the full-FF++ runs (same method as scripts/paper_stats.py).

python scripts/paper_stats_fullff.py [--boot 1000]

Seed-mean video AUC with a 95% bootstrap CI over videos (stratified by label) on DFD, Celeb-DF (official list) and
DeeperForensics (DFO), clean and degraded; cross = mean of DFD and Celeb-DF (as in the main paper tables). Paired
differences resample the same videos for both models. Also lists the reduced-FF++ models next to their full-FF++
versions (different training data, same test videos, so these pairs are paired over videos too). Writes results/fullff/paper_stats_fullff{,_pairs}.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paper_stats import boot_idx, load, seed_mean_auc  # noqa: E402
from utils.config import REPO_ROOT  # noqa: E402

MODELS = {"b1_swin_full": "B1-full", "c1_clip_lora_full": "C1-full", "c2_clip_sbi_full": "C2-full",
          "f1_grace_dct_full": "F1-full", "f1h_grace_dct_h264_full": "F1h-full", "s3f_kd_f1full": "S3f",
          "s3fh_kd_f1hfull_h264": "S3fh",
          "b1_swin": "B1", "c1_clip_lora": "C1", "c2_clip_sbi": "C2", "f1_grace_dct": "F1", "f1h_grace_dct_h264": "F1h",
          "s3_kd_full": "S3", "s3hh_kd_f1h_h264": "S3hh"}
PAIRS = [("c1_clip_lora_full", "f1_grace_dct_full"), ("c1_clip_lora_full", "f1h_grace_dct_h264_full"),
         ("c2_clip_sbi_full", "f1_grace_dct_full"), ("c2_clip_sbi_full", "f1h_grace_dct_h264_full"),
         ("f1_grace_dct_full", "f1h_grace_dct_h264_full"), ("b1_swin_full", "f1_grace_dct_full"),
         ("c1_clip_lora_full", "c2_clip_sbi_full"),
         ("s3_kd_full", "s3f_kd_f1full"), ("s3_kd_full", "s3fh_kd_f1hfull_h264"), ("s3hh_kd_f1h_h264", "s3fh_kd_f1hfull_h264"),
         ("f1_grace_dct", "f1_grace_dct_full"), ("c1_clip_lora", "c1_clip_lora_full"), ("b1_swin", "b1_swin_full")]
SPLITS = ["dfd_test", "celebdf_test", "dfo_test"]
DEGRADES = ["", "_jpeg30", "_down0.25", "_h26428", "_h26434", "_h26440"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows, pair_rows = [], []
    for deg in DEGRADES:
        data = {}
        for m in MODELS:
            per = {s: r for s in SPLITS if (r := load(m, s + deg, [42, 1, 2])) is not None}
            if per:
                data[m] = per
        boots, dist = {}, {m: {} for m in data}
        for s in SPLITS:
            have = [m for m in data if s in data[m]]
            if not have:
                continue
            ids = sorted(set.intersection(*(set(data[m][s][2]) for m in have)))
            for m in have:
                y, P, mids = data[m][s]
                keep = np.isin(np.array(mids), ids)
                data[m][s] = (y[keep], P[:, keep], ids)
            boots[s] = boot_idx(data[have[0]][s][0], args.boot, rng)
            for m in have:
                y, P, _ = data[m][s]
                dist[m][s] = np.array([seed_mean_auc(y, P, i) for i in boots[s]])
                dist[m][s + "_point"] = seed_mean_auc(y, P)
        for m, d in dist.items():
            if "dfd_test" in d and "celebdf_test" in d:
                d["cross"] = (d["dfd_test"] + d["celebdf_test"]) / 2
                d["cross_point"] = (d["dfd_test_point"] + d["celebdf_test_point"]) / 2
            for s in [x for x in SPLITS + ["cross"] if x in d]:
                lo, hi = np.percentile(d[s], [2.5, 97.5])
                n_seeds = next(iter(data[m].values()))[1].shape[0]
                rows.append(dict(condition=deg.strip("_") or "clean", model=MODELS[m], split=s.replace("_test", ""),
                                 n_seeds=n_seeds, auc=d[s + "_point"], ci_low=lo, ci_high=hi))
        for a, b in PAIRS:
            if a not in dist or b not in dist:
                continue
            for s in SPLITS + ["cross"]:
                if s not in dist[a] or s not in dist[b]:
                    continue
                diff = dist[b][s] - dist[a][s]
                point = dist[b][s + "_point"] - dist[a][s + "_point"]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
                pair_rows.append(dict(condition=deg.strip("_") or "clean", comparison=f"{MODELS[b]} - {MODELS[a]}",
                                      split=s.replace("_test", ""), diff=point, ci_low=lo, ci_high=hi, p_boot=p))
        print(deg or "clean", "done", flush=True)
    out = REPO_ROOT / "results" / "fullff"
    pd.DataFrame(rows).to_csv(out / "paper_stats_fullff.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(out / "paper_stats_fullff_pairs.csv", index=False)
    print(f"{len(rows)} model rows, {len(pair_rows)} pair rows -> {out}")


if __name__ == "__main__":
    main()

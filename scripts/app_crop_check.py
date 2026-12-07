"""App crops vs training crops on real test videos (29 Nov 2026).

For each video: crops made the old app way (margin 1.02, frames by seeking at linspace(0, n - 1)) and the new way
(margin 0.93, training frame rule, decoded in order), each scored by the app engines exactly as app/pipeline.py
analyse() does (mean probability of front-facing faces). Reference: the per-video mean probability of the same
model on the training crops (run predictions, temperature 1, so compared through the logit-free AUC and the
correlation only).

python scripts/app_crop_check.py <release_dir> <out_csv> [--per-method 8] [--reals 40] [--dfo 30]
  <release_dir> holds v1 files at the top and v2 files in v2_full_ffpp/ (a snapshot of the HF model repo).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import pipeline  # noqa: E402
from app.pipeline import DeepEngine, FaceCropper, QuickEngine, pose_ok  # noqa: E402

DATA = Path(os.environ.get("GRACE_REPO_ROOT", ROOT))


def old_frames(path: str, n: int = 32):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    out = []
    for i in np.linspace(0, max(total - 1, 0), num=min(n, max(total, 1))).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def video_list(a) -> pd.DataFrame:
    rows = []
    t = pd.read_csv(DATA / "splits/fullff_test.csv", dtype=str).drop_duplicates("video_id")
    for m, g in t.groupby("method"):
        g = g.sample(n=a.reals if m == "real" else a.per_method, random_state=0)
        for r in g.itertuples():
            vid = r.video_id.split("_", 2)[-1] if m != "real" else r.video_id.split("_")[1]
            p = (DATA / "ff++_full/original_sequences/youtube/c23/videos" / f"{vid}.mp4" if m == "real" else
                 DATA / "ff++_full/manipulated_sequences" / m / "c23/videos" / f"{vid}.mp4")
            rows.append({"video_id": r.video_id, "set": "fullff_test", "method": m, "label": int(r.label), "path": p})
    d = pd.read_csv(DATA / "splits/dfo_test.csv", dtype=str).drop_duplicates("video_id")
    d = d[d.label == "1"].sample(n=a.dfo, random_state=0)
    for r in d.itertuples():
        p = DATA / "deeperforensics/manipulated_videos/end_to_end" / (r.video_id.replace("dfo_fake_", "") + ".mp4")
        rows.append({"video_id": r.video_id, "set": "dfo_test", "method": "DeeperForensics", "label": 1, "path": p})
    df = pd.DataFrame(rows)
    missing = df[~df.path.map(Path.exists)]
    if len(missing):
        sys.exit(f"{len(missing)} videos missing, e.g. {missing.path.iloc[0]}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("release")
    ap.add_argument("out")
    ap.add_argument("--per-method", type=int, default=8)
    ap.add_argument("--reals", type=int, default=40)
    ap.add_argument("--dfo", type=int, default=30)
    a = ap.parse_args()
    rel = Path(a.release)
    T = lambda p: json.loads(Path(p).read_text())["temperature"]  # noqa: E731
    engines = {
        "v1_deep": DeepEngine(rel / "grace_teacher.pth", T(rel / "grace_teacher_temperature.json")),
        "v2_deep": DeepEngine(rel / "v2_full_ffpp/grace_teacher.pth", T(rel / "v2_full_ffpp/grace_teacher_temperature.json")),
        "v2_deep_f1": DeepEngine(rel / "v2_full_ffpp/grace_teacher_f1.pth", T(rel / "v2_full_ffpp/grace_teacher_f1_temperature.json")),
        "v1_quick": QuickEngine(rel / "grace_student.onnx", rel / "grace_student.json", T(rel / "grace_student_s3_temperature.json")),
        "v2_quick": QuickEngine(rel / "v2_full_ffpp/grace_student.onnx", rel / "v2_full_ffpp/grace_student.json",
                                T(rel / "v2_full_ffpp/grace_student_s3_temperature.json")),
    }
    vids = video_list(a)
    cropper = FaceCropper()
    out, t0 = [], time.time()
    for k, v in enumerate(vids.itertuples()):
        for crop_name, margin, frames_fn in (("old", 1.02, old_frames), ("new", 0.93, pipeline.sample_frames)):
            pipeline.MARGIN = margin
            found = [c for c in (cropper.crop_with_pose(f) for f in frames_fn(str(v.path))) if c is not None]
            rec = {"video_id": v.video_id, "set": v.set, "method": v.method, "label": v.label, "crop": crop_name,
                   "n_faces": len(found)}
            if len(found) >= 4:
                ok = [pose_ok(y, p) for _, y, p in found]
                for name, e in engines.items():
                    res = e.run([c for c, _, _ in found])
                    used = [r for r, o in zip(res, ok) if o] if sum(ok) >= 4 else res
                    rec[name] = float(np.mean([r.prob for r in used]))
            out.append(rec)
        if (k + 1) % 10 == 0:
            print(f"{k + 1}/{len(vids)} videos, {(time.time() - t0) / (k + 1):.1f} s each", flush=True)
            pd.DataFrame(out).to_csv(a.out, index=False)
    pd.DataFrame(out).to_csv(a.out, index=False)
    print(f"done: {len(vids)} videos in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()

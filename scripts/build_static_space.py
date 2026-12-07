"""Assemble the free static Hugging Face Space: the Quick check running in the visitor's browser (app/browser).

python scripts/build_static_space.py <out_dir> [--revision v2.1-full-ffpp]
Copies the page (app/browser + app/web/app.css + favicon), the S3fh student (ONNX, concept weights, temperature, band
cuts) from the model repo, and the MediaPipe Face Landmarker model. Upload <out_dir> to a Space with sdk: static.
"""
import argparse
import shutil
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
FILES = ["grace_student.onnx", "grace_student.json", "grace_student_s3_temperature.json", "grace_student_s3_bands.json"]
LANDMARKER = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
README = """---
title: GRACE Deepfake Check
emoji: 🔍
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: Explainable deepfake check that runs in your browser
models:
  - grace-cap/grace-deepfake-models
---

# GRACE Deepfake Check (in your browser)

Upload a face photo or a short video. GRACE answers **Likely fake**, **Can't tell** or **Looks real** in plain words
and shows the clues behind the answer on the face. The check runs entirely in the browser (ONNX Runtime Web and
MediaPipe Face Landmarker): the file is never uploaded.

- Model: S3fh, a 4.7 M-parameter student distilled from the GRACE teacher F1h-full
  ([grace-cap/grace-deepfake-models](https://huggingface.co/grace-cap/grace-deepfake-models), `v2_full_ffpp/`).
- Face crops reproduce the training crops (checked on 110 test videos: video scores correlate at 0.997 with the
  training pipeline).
- Verdict limits were chosen on DFD, a dataset the model never trained on.

Code: https://github.com/pes1ug23cs178/CAPSTONE_PW_26_RJ_02 (branch `webui`, `app/browser/`). A result is evidence,
not proof: the model learned from face-swap and reenactment videos and can be fooled by new generators, strong
compression and faces seen from the side.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--revision", default="v2.1-full-ffpp")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "model").mkdir(parents=True)
    for f in ("index.html", "app.js"):
        shutil.copy2(ROOT / "app/browser" / f, out / f)
    (out / "app.css").write_text((ROOT / "app/web/app.css").read_text(encoding="utf-8") +
                                 (ROOT / "app/browser/extra.css").read_text(encoding="utf-8"), encoding="utf-8")
    shutil.copy2(ROOT / "app/web/favicon.svg", out / "favicon.svg")
    for f in FILES:
        shutil.copy2(hf_hub_download("grace-cap/grace-deepfake-models", f"v2_full_ffpp/{f}", revision=a.revision), out / "model" / f)
    urllib.request.urlretrieve(LANDMARKER, out / "model" / "face_landmarker.task")
    (out / "README.md").write_text(README, encoding="utf-8")
    print(sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()

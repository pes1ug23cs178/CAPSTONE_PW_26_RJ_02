"""S3fh scores with MediaPipe-mapped crops (as the browser will make them) vs SFD crops, on the app-check videos."""
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
sys.path.insert(0, "C:/Users/Student3/Downloads/Deepak_webui")
import mediapipe as mp  # noqa: E402
from mediapipe.tasks.python import BaseOptions, vision  # noqa: E402

from app.pipeline import QuickEngine, frame_index  # noqa: E402

HERE = Path(__file__).parent
REL = Path(sorted(Path("C:/hfst/hub/models--grace-cap--grace-deepfake-models/snapshots").iterdir())[-1]) / "v2_full_ffpp"
L_EYE = [33, 133, 160, 159, 158, 144, 145, 153]
R_EYE = [362, 263, 387, 386, 385, 373, 374, 380]
MARGIN = 0.93
YAW = (0.8326, 0.0020)
PITCH = (0.9235, 0.0659)
LIM = {"yaw": (-0.576, 0.571), "pitch": (0.174, 0.641)}


def find_face(lm, rgb, prev):
    """Landmarks in frame pixels: around the previous face, then the whole frame, then 9 half-size tiles."""
    h, w = rgb.shape[:2]
    regions = []
    if prev is not None:
        cx, cy, s = prev
        half = 1.5 * s
        regions.append((int(max(cx - half, 0)), int(max(cy - half, 0)), int(min(cx + half, w)), int(min(cy + half, h))))
    regions.append((0, 0, w, h))
    regions += [(x0, y0, x0 + w // 2, y0 + h // 2) for y0 in (0, h // 4, h // 2) for x0 in (0, w // 4, w // 2)]
    for x0, y0, x1, y1 in regions:
        if x1 - x0 < 32 or y1 - y0 < 32:
            continue
        m = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[y0:y1, x0:x1])))
        if m.face_landmarks:
            return np.array([[x0 + q.x * (x1 - x0), y0 + q.y * (y1 - y0)] for q in m.face_landmarks[0]])
    return None


def mp_crop(rgb, p, size=224):
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    mw, mh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2 - 0.0047 * mw, (y0 + y1) / 2 - 0.0849 * mh
    side = (0.3360 * mw + 0.8525 * mh) * MARGIN
    le, re = p[L_EYE].mean(0), p[R_EYE].mean(0)
    ang = math.degrees(math.atan2(re[1] - le[1], re[0] - le[0]))
    m = cv2.getRotationMatrix2D((cx, cy), ang, size / side)
    m[0, 2] += size / 2 - cx
    m[1, 2] += size / 2 - cy
    eyes = (le + re) / 2
    dl, dr = np.linalg.norm(p[4] - p[234]), np.linalg.norm(p[4] - p[454])
    yaw = YAW[0] * (dl - dr) / (dl + dr) + YAW[1]
    pitch = PITCH[0] * np.linalg.norm(p[4] - eyes) / np.linalg.norm(p[152] - eyes) + PITCH[1]
    ok = LIM["yaw"][0] <= yaw <= LIM["yaw"][1] and LIM["pitch"][0] <= pitch <= LIM["pitch"][1]
    return cv2.warpAffine(rgb, m, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT), ok


def main():
    t = json.loads((REL / "grace_student_s3_temperature.json").read_text())["temperature"]
    q = QuickEngine(REL / "grace_student.onnx", REL / "grace_student.json", t)
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HERE / "face_landmarker.task")), num_faces=1))
    ref = pd.read_csv("C:/Users/Student3/Downloads/Deepak/results/fullff/app_crop_check.csv")
    ref = ref[ref.crop == "new"].set_index("video_id")
    sys.path.insert(0, "C:/Users/Student3/Downloads/Deepak_webui/scripts")
    from app_crop_check import video_list
    vids = video_list(type("A", (), {"per_method": 8, "reals": 40, "dfo": 30})())
    rows = []
    for v in vids.itertuples():
        cap = cv2.VideoCapture(str(v.path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        crops, oks, prev = [], [], None
        for i in frame_index(n, 32):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            pts = find_face(lm, rgb, prev)
            if pts is not None:
                (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
                prev = ((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0))
                c, o = mp_crop(rgb, pts)
                crops.append(c)
                oks.append(o)
        cap.release()
        if len(crops) < 4:
            rows.append(dict(video_id=v.video_id, label=v.label, n=len(crops), mp=np.nan, sfd=ref.loc[v.video_id, "v2_quick"]))
            continue
        res = q.run(crops)
        used = [r for r, o in zip(res, oks) if o] if sum(oks) >= 4 else res
        rows.append(dict(video_id=v.video_id, label=v.label, n=len(crops), mp=float(np.mean([r.prob for r in used])),
                         sfd=ref.loc[v.video_id, "v2_quick"]))
    d = pd.DataFrame(rows)
    d.to_csv(HERE / "mp_check.csv", index=False)
    print("videos with < 4 MediaPipe faces:", int(d.mp.isna().sum()), "mean faces", d.n.mean())
    d = d.dropna()
    r = d[d.label == 0]
    print(f"AUC mp {roc_auc_score(d.label, d.mp):.3f} sfd {roc_auc_score(d.label, d.sfd):.3f}; corr {np.corrcoef(d.mp, d.sfd)[0, 1]:.3f}; "
          f"mean |diff| {np.abs(d.mp - d.sfd).mean():.3f}; real>=.65 mp {(r.mp >= .65).mean():.2f} sfd {(r.sfd >= .65).mean():.2f}")


if __name__ == "__main__":
    main()

"""Fit the MediaPipe -> SFD face-box mapping for the in-browser crop (and compare head-pose proxies).

For frames of FF++ test and DFO videos: SFD box + FAN 68 landmarks (app/pipeline.py FaceCropper, as in training) and
MediaPipe Face Landmarker landmarks (same .task model as the browser). Writes calib.csv with both per face.
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
sys.path.insert(0, "C:/Users/Student3/Downloads/Deepak_webui")
import mediapipe as mp  # noqa: E402
from mediapipe.tasks.python import BaseOptions, vision  # noqa: E402

from app.pipeline import FaceCropper, head_pose  # noqa: E402

HERE = Path(__file__).parent
DATA = Path("C:/Users/Student3/Downloads/Deepak")
L_EYE = [33, 133, 160, 159, 158, 144, 145, 153]      # image-left eye
R_EYE = [362, 263, 387, 386, 385, 373, 374, 380]     # image-right eye


def videos(n_real=25, n_fake=25, n_dfo=15):
    t = pd.read_csv(DATA / "splits/fullff_test.csv", dtype=str).drop_duplicates("video_id")
    out = []
    for r in t[t.method == "real"].sample(n_real, random_state=1).itertuples():
        out.append(DATA / "ff++_full/original_sequences/youtube/c23/videos" / (r.video_id.split("_")[1] + ".mp4"))
    for r in t[t.method != "real"].sample(n_fake, random_state=1).itertuples():
        out.append(DATA / "ff++_full/manipulated_sequences" / r.method / "c23/videos" / (r.video_id.split("_", 2)[-1] + ".mp4"))
    d = pd.read_csv(DATA / "splits/dfo_test.csv", dtype=str).drop_duplicates("video_id")
    for r in d[d.label == "1"].sample(n_dfo, random_state=1).itertuples():
        out.append(DATA / "deeperforensics/manipulated_videos/end_to_end" / (r.video_id.replace("dfo_fake_", "") + ".mp4"))
    return out


def main():
    fc = FaceCropper()
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HERE / "face_landmarker.task")), num_faces=1))
    rows = []
    for v in videos():
        cap = cv2.VideoCapture(str(v))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in np.linspace(5, n - 5, 6).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            res = fc.fa.get_landmarks_from_image(rgb, return_bboxes=True)
            if res is None or res[0] is None or not len(res[0]):
                continue
            lms, _, boxes = res
            k = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
            fan, box = lms[k], np.array(boxes[k][:4])
            m = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            if not m.face_landmarks:
                continue
            p = np.array([[q.x * w, q.y * h] for q in m.face_landmarks[0]])
            yaw, pitch = head_pose(fan)
            le, re = p[L_EYE].mean(0), p[R_EYE].mean(0)
            eyes = (le + re) / 2
            nose, chin, jl, jr = p[4], p[152], p[234], p[454]
            dl, dr = np.linalg.norm(nose - jl), np.linalg.norm(nose - jr)
            rows.append(dict(video=v.name, frame=int(i), w=w, h=h,
                             sfd_x0=box[0], sfd_y0=box[1], sfd_x1=box[2], sfd_y1=box[3],
                             mp_x0=p[:, 0].min(), mp_y0=p[:, 1].min(), mp_x1=p[:, 0].max(), mp_y1=p[:, 1].max(),
                             fan_ang=np.degrees(np.arctan2(*(fan[42:48].mean(0) - fan[36:42].mean(0))[::-1])),
                             mp_ang=np.degrees(np.arctan2(*(re - le)[::-1])),
                             yaw=yaw, pitch=pitch, mp_yaw=(dl - dr) / (dl + dr),
                             mp_pitch=np.linalg.norm(nose - eyes) / np.linalg.norm(chin - eyes)))
        cap.release()
        print(v.name, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(HERE / "calib.csv", index=False)


if __name__ == "__main__":
    main()

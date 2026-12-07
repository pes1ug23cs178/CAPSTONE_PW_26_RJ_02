---
title: GRACE Deepfake Check
emoji: 🔍
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Explainable deepfake check for face photos and videos
models:
  - grace-cap/grace-deepfake-models
---

# GRACE Deepfake Check

Upload a face photo or a short video. GRACE answers **Likely fake**, **Can't tell** or **Looks real** in plain words
and shows the clues behind the answer on the face.

- **Careful check**: F1h-full, the GRACE teacher (CLIP ViT-L/14 + LoRA, DCT branch, 10-clue decision layer) trained
  on full FaceForensics++ with H.264 augmentation. On this free CPU host it is slow (see the page for the wait).
- **Quick check**: S3fh, a 4.7 M-parameter student distilled from it (ONNX Runtime).
- 16 frames per video. Uploads are deleted when the check ends; results after 30 minutes.

Models: [grace-cap/grace-deepfake-models](https://huggingface.co/grace-cap/grace-deepfake-models) (`v2_full_ffpp/`,
tag `v2.1-full-ffpp`). Code: https://github.com/pes1ug23cs178/CAPSTONE_PW_26_RJ_02 (branch `webui`, `app/server.py`).

A result is evidence, not proof. The model learned from face-swap and reenactment videos and can be fooled by new
generators, very strong compression and faces seen from the side.

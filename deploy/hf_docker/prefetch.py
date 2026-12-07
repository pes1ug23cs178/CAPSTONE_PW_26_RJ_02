"""Build step: download the model files and backbones into the image and check that both engines load and run."""
import numpy as np

from app import render
from app.pipeline import FaceCropper

rel = render.release_dir()
print("model files:", rel, sorted(p.name for p in rel.iterdir()))
crop = FaceCropper("cpu")  # downloads the SFD detector and the landmark network
face = np.full((224, 224, 3), 128, np.uint8)
for mode in ("Quick", "Deep"):  # Deep downloads the frozen CLIP ViT-L/14 backbone through timm
    e = render.engine(mode)
    print(mode, e.name, "prob on a grey square:", round(e.run([face])[0].prob, 3))
print("prefetch OK")

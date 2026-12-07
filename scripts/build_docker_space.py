"""Assemble the Hugging Face Docker Space (deploy/hf_docker/ + the code the web app imports) into one folder.

python scripts/build_docker_space.py <out_dir>
Then upload <out_dir> to the Space repo (repo type "space"). Only code goes in; the model files are downloaded from
the model repo while the image builds (deploy/hf_docker/prefetch.py). The older Gradio Space: scripts/build_space.py.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ["app/__init__.py", "app/server.py", "app/jobs.py", "app/render.py", "app/pipeline.py", "app/web",
        "evaluate.py", "models", "data", "explain", "utils", "configs/paths.yaml"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "make_*.py")


def main() -> None:
    out = Path(sys.argv[1])
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "deploy/hf_docker", out)
    for c in CODE:
        src, dst = ROOT / c, out / c
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, ignore=SKIP) if src.is_dir() else shutil.copy2(src, dst)
    (out / "results").mkdir()
    # Careful check = F1h-full (label "F1H" on the page); no runs/ in the image, so the released file is used
    (out / "results/final_teacher.json").write_text(json.dumps({"name": "f1h_grace_dct_h264_full"}))
    files = [p for p in out.rglob("*") if p.is_file()]
    print(f"{out}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

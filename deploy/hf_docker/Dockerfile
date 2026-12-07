# GRACE web app (app/server.py, our own page) on a free Hugging Face CPU Space.
# Everything the app needs (code, packages, model files, CLIP backbone, face detector) goes into the image at build
# time, so a start or a wake-up from sleep downloads nothing.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/hf TORCH_HOME=/home/user/torch PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 \
    TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .
ENV GRACE_MODEL_REPO=grace-cap/grace-deepfake-models GRACE_MODEL_REVISION=v2.1-full-ffpp \
    GRACE_MODEL_SUBDIR=v2_full_ffpp GRACE_DEVICE=cpu
RUN python prefetch.py

ENV HF_HUB_OFFLINE=1 GRACE_ONLINE=1 HOST=0.0.0.0 PORT=7860 GRACE_PROXY_HOPS=1 \
    GRACE_FRAMES=16 GRACE_WORKERS_DEEP=1 GRACE_WORKERS_QUICK=1 GRACE_TIMEOUT=300 GRACE_MAX_MB=50 \
    GRACE_MAX_WAITING=12
EXPOSE 7860
CMD ["python", "-m", "app.server"]

# Gemeinsame Laufzeit fuer alle BA-Skripte direkt auf dem NVIDIA Jetson.
# Das Basis-Image MUSS zur installierten JetPack-Version passen.
ARG JETSON_BASE_IMAGE=nvcr.io/nvidia/pytorch:25.06-py3-igpu
FROM ${JETSON_BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/models/huggingface \
    HUGGINGFACE_HUB_CACHE=/app/models/huggingface/hub \
    TORCH_HOME=/app/models/torch \
    PYTHONPATH=/app

# Systembibliotheken fuer OpenCV und Bildverarbeitung.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libgomp1 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-jetson.txt /app/requirements-jetson.txt

# torch und torchvision werden NICHT von PyPI installiert.
# Beide muessen aus dem NVIDIA-Image kommen, damit CUDA/JetPack zusammenpassen.
RUN python3 -m pip install --no-cache-dir -r /app/requirements-jetson.txt \
    && python3 -m pip install --no-cache-dir --no-deps \
        basicsr-fixed==1.4.2 \
        realesrgan==0.3.0 \
    && python3 -c "import torch, torchvision, cv2, diffusers, flask, basicsr, realesrgan; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA available at runtime:', torch.cuda.is_available())"

RUN mkdir -p /app/scripts /app/models /app/data /app/outputs /app/logs

# Der Container bleibt aktiv. Die BA-Skripte werden bei Bedarf per docker compose exec gestartet.
CMD ["bash", "-lc", "sleep infinity"]

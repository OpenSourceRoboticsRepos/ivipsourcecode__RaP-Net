# RaP-Net (IROS 2021) - inference with the released weights, CPU or GPU.
#   docker build -t osrr/ivipsourcecode__rap-net:demo .
#   docker run --rm --init osrr/ivipsourcecode__rap-net:demo       # headless, offline, CPU, a few minutes
# Keep the figure: add -v <empty writable dir>:/out -e DEMO_OUT=/out
# HPatches evaluation (data not in the image): see docker/eval_hpatches.py and CLAUDE.md
FROM python:3.7-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
# SciPy 1.2 is the last series with scipy.misc.imresize, which extract_features.py needs
RUN pip install --no-cache-dir numpy==1.19.5 scipy==1.2.3 pillow==8.4.0 imageio==2.9.0 matplotlib==3.3.4 \
    tqdm==4.64.1 opencv-python-headless==4.5.5.64 torch==1.7.1

WORKDIR /opt/RaP-Net
COPY . .
# weights of GitHub release 1.0, checked by SHA-256
RUN python docker/fetch_weights.py /opt/RaP-Net

RUN useradd -m demo
USER demo
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/RaP-Net:/opt/RaP-Net/docker MPLBACKEND=Agg
CMD ["python", "docker/run_demo.py"]

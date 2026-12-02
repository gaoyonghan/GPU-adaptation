# Supply an approved CUDA-devel Ubuntu 22.04 image by digest.
ARG BASE_IMAGE
ARG NODE_IMAGE
FROM ${NODE_IMAGE} AS node_runtime
FROM ${BASE_IMAGE}
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip build-essential git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv --copies /opt/venvs/mask-eval
ENV PATH="/opt/venvs/mask-eval/bin:$PATH"
ENV PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
RUN python -m pip install pip setuptools wheel ninja packaging
RUN python -m pip install torch==2.12.0+cu126 torchvision==0.27.0+cu126 --index-url https://download.pytorch.org/whl/cu126
COPY mask-generation/lirongfu/environment/mask-eval.txt /tmp/task-requirements.txt
RUN python -m pip install --no-build-isolation -r /tmp/task-requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126 \
    && python -m pip check
COPY --from=node_runtime /usr/local/bin/node /usr/local/bin/node
RUN node --version
WORKDIR /workspace
CMD ["bash"]

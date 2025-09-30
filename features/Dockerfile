FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y \
    ffmpeg \
    git \
    wget \
    curl \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    python3 \
    python3-pip && \
    rm -rf /var/lib/apt/lists/*


COPY requirements.txt .
RUN pip3 install --upgrade pip

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt



WORKDIR /app
COPY . .



CMD ["flask", "run", "--host=0.0.0.0", "--port=8003"]

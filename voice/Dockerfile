# Lightweight CUDA + Python base image
# FROM nvidia/cuda:11.8.0-runtime-ubuntu20.04
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

# system tools and audio support
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y \
    ffmpeg libsndfile1 python3-pip tzdata && \
    rm -rf /var/lib/apt/lists/*


# Python + ONNX Runtime GPU
RUN pip3 install --upgrade pip && pip3 install onnxruntime-gpu

# app setup
WORKDIR /app
COPY requirements.txt .
RUN pip3 install -r requirements.txt

COPY app.py .
EXPOSE 8001

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]



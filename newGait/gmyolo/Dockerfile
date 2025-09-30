
FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace

# Install OS dependencies
RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-dev ffmpeg libgl1 libglib2.0-0 git curl wget && \
    rm -rf /var/lib/apt/lists/*

# Upgrade pip tools
RUN pip3 install --upgrade pip setuptools wheel

# Install PyTorch (CUDA 12.8 build)
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Install GMFlow dependencies
RUN pip3 install numpy pandas matplotlib opencv-python einops \
    imageio seaborn scikit-image tensorboard protobuf tqdm

# Install YOLOv8
RUN pip3 install ultralytics

# Clone GMFlow and set working directory
RUN git clone https://github.com/haofeixu/gmflow.git
COPY pretrained/ /workspace/gmflow/

#setup fast api server
RUN pip install fastapi uvicorn[standard] python-multipart
COPY app.py /workspace/gmflow/app.py

WORKDIR /workspace/gmflow


# fast api entrypoint
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8009"]

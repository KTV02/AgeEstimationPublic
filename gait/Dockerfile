# CUDA 11.6 + cuDNN 8 runtime — last release whose PyTorch wheels
# still include the sm_52 kernel (GTX 970) but also run on Ada GPUs
# FROM nvidia/cuda:11.6.2-cudnn8-runtime-ubuntu20.04
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# ---------- system python ----------
RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 python3-pip python3-setuptools curl && \
    ln -sf /usr/bin/python3 /usr/bin/python && \
    rm -rf /var/lib/apt/lists/*


# ---------- Python wheels ----------
# 1) numpy<2 to avoid current ABI break
# 2) PyTorch 1.12.1 + cu116 (supports sm_52 … sm_89)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "numpy<2" && \
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
    #pip install --no-cache-dir \
    #    torch==1.12.1+cu116 \
     #   torchvision==0.13.1+cu116 \
      #  -f https://download.pytorch.org/whl/torch_stable.html

# ---------- your extra deps ----------
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---------- app & model ----------
COPY app.py .
COPY model.pth .

EXPOSE 8002
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8002"]

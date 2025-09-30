
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git wget unzip ffmpeg libgl1-mesa-glx libglib2.0-0 python3 \
    python3-opencv python3-pip build-essential cmake \
    && apt-get clean

# Upgrade pip and basic tools
RUN pip install --upgrade pip
RUN pip install cython wheel setuptools ninja


RUN pip install torch==2.7.1+cu128 torchaudio==2.7.1+cu128 torchvision --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu128 

# Install OpenCV (latest stable version with Python 3 support)
RUN pip install opencv-python

# Install Detectron2 (stable via git)
RUN pip install 'git+https://github.com/facebookresearch/detectron2.git'

# Clone Detectron2 repo just to access DensePose project
RUN git clone https://github.com/facebookresearch/detectron2.git /detectron2

# Set working directory to DensePose inside Detectron2
WORKDIR /detectron2/projects/DensePose

# Install extra dependencies (not in requirements.txt)
RUN pip install fvcore iopath termcolor matplotlib scipy scikit-image

RUN ln -s /usr/bin/python3 /usr/bin/python

# Optional: Install COCO API
RUN git clone https://github.com/cocodataset/cocoapi.git /cocoapi && \
    cd /cocoapi/PythonAPI && python setup.py build_ext install

COPY  model_final_d366fa.pkl /detectron2/

RUN pip install av

RUN pip install matplotlib

# Set working directory for running inference
#WORKDIR /workspace

#CMD ["/bin/bash"]

# Install FastAPI and Uvicorn
RUN pip install fastapi uvicorn python-multipart

#patch apply_net to work with png
#RUN sed -i 's/file_name \+ ".annotated"/file_name + ".annotated.png"/' /detectron2/projects/DensePose/apply_net.py
# Fix OpenCV imwrite error by ensuring a valid image extension
RUN sed -i 's/\.annotated"/.annotated.png"/g' /detectron2/projects/DensePose/apply_net.py

#get only mask from densepose
RUN sed -i 's/image = cv2.cvtColor(entry\["image"\], cv2.COLOR_BGR2GRAY).*/image = np.zeros_like(entry["image"])/; s/image = np.tile.*//' /detectron2/projects/DensePose/apply_net.py


# Copy your app
COPY app.py /app/app.py
WORKDIR /app

# Set default command to start the API
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8008"]



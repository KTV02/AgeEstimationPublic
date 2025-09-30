FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV VENV_ALPHAPOSE=/opt/venv_alphapose
ENV PATH="$VENV_ALPHAPOSE/bin:$PATH"
ENV PYTHONPATH="$VENV_ALPHAPOSE/lib/python3.10/site-packages"

# -------------------- System Dependencies --------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3.10-venv \
    build-essential cmake git pkg-config \
    ffmpeg libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
    libx264-dev libx265-dev libv4l-dev libgtk2.0-dev \
    libjpeg-dev libpng-dev libtiff-dev \
    libosmesa6-dev libgl1-mesa-dev libglu1-mesa-dev \
    wget curl && \
    rm -rf /var/lib/apt/lists/*

# -------------------- Python venv + PyTorch --------------------
RUN python3.10 -m venv $VENV_ALPHAPOSE && \
    $VENV_ALPHAPOSE/bin/pip install --upgrade pip setuptools wheel

RUN $VENV_ALPHAPOSE/bin/pip install \
    torch torchvision torchaudio \
    --extra-index-url https://download.pytorch.org/whl/cu128

# -------------------- OpenCV from source --------------------
WORKDIR /opt
RUN git clone --depth 1 --branch 4.6.0 https://github.com/opencv/opencv.git && \
    git clone --depth 1 --branch 4.6.0 https://github.com/opencv/opencv_contrib.git

RUN mkdir -p /opt/opencv/build && cd /opt/opencv/build && \
    cmake -D CMAKE_BUILD_TYPE=RELEASE \
          -D CMAKE_INSTALL_PREFIX=/usr/local \
          -D OPENCV_EXTRA_MODULES_PATH=/opt/opencv_contrib/modules \
          -D WITH_FFMPEG=ON \
          -D WITH_V4L=ON \
          -D WITH_OPENGL=ON \
          -D BUILD_opencv_python3=ON \
          -D PYTHON3_EXECUTABLE=$VENV_ALPHAPOSE/bin/python \
          -D PYTHON3_INSTALL_PATH=$PYTHONPATH \
          -D BUILD_EXAMPLES=OFF \
          .. && \
    make -j$(nproc) && make install && ldconfig

RUN find /usr/local/lib -name "cv2*.so" -exec cp {} $PYTHONPATH/cv2.so \;

# -------------------- Python Requirements --------------------
RUN $VENV_ALPHAPOSE/bin/pip install --upgrade pip setuptools wheel
RUN $VENV_ALPHAPOSE/bin/pip install numpy==1.22.4 
RUN $VENV_ALPHAPOSE/bin/pip install cython


RUN $VENV_ALPHAPOSE/bin/pip install \
    matplotlib==3.6.3 scipy==1.9.3 contourpy==1.0.7 \
    pycocotools boto3 fastapi uvicorn python-multipart

# -------------------- AlphaPose --------------------
WORKDIR /build
RUN git clone https://github.com/WildflowerSchools/AlphaPose.git
WORKDIR /build/AlphaPose

RUN sed -i '/def is_installed/,/^$/d' setup.py && \
    sed -i "/if not is_installed('cython_bbox'):/,/return False/d" setup.py && \
    sed -i '/setup_requires/d' setup.py && \
    sed -i '/install_requires *=/,/]/s/"numpy[^"]*",\?//g' setup.py && \
    rm -f pyproject.toml

# remove install_requires to prevent pip from uninstalling numpy
RUN sed -i 's/install_requires=\[.*\],/install_requires=[],/' /build/AlphaPose/setup.py

RUN $VENV_ALPHAPOSE/bin/pip install git+https://github.com/H4dr1en/cython_bbox.git@patch-1

RUN $VENV_ALPHAPOSE/bin/pip install numpy

RUN rm -f /build/AlphaPose/pyproject.toml
RUN TORCH_CUDA_ARCH_LIST="12.0" $VENV_ALPHAPOSE/bin/pip install --no-build-isolation .


# -------------------- Prefetch ResNet Models --------------------
RUN $VENV_ALPHAPOSE/bin/python -c "import torchvision.models as tm; tm.resnet152(pretrained=True)"
RUN $VENV_ALPHAPOSE/bin/python -c "import torchvision.models as tm; tm.resnet50(pretrained=True)"

# -------------------- Add model files --------------------
WORKDIR /app
COPY yolov3-spp.weights /build/AlphaPose/detector/yolo/data/yolov3-spp.weights
COPY model/ ./model/


#Fix numpy and alphapose
RUN /opt/venv_alphapose/bin/pip install "numpy<2"

WORKDIR /build/AlphaPose
RUN PYTHONPATH=. /opt/venv_alphapose/bin/python setup.py build_ext --inplace


RUN apt-get update && apt-get install -y python3-tk

#patch demo inference script of alphapose to output with black background
RUN sed -i '/writer.save(boxes, scores, ids, hm, cropped_boxes, orig_img, im_name)/c\                black_img = np.zeros(orig_img.shape, dtype=np.uint8); writer.save(boxes, scores, ids, hm, cropped_boxes, black_img, im_name)' /build/AlphaPose/scripts/demo_inference.py

COPY app.py ./app.py


CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8010"]

FROM tensorflow/tensorflow:2.15.0-gpu

ENV DEBIAN_FRONTEND=noninteractive

# System packages
RUN apt-get update && apt-get install -y \
    git \
    curl \
    unzip \
    ffmpeg \
    libgl1-mesa-glx \
    gfortran \
    build-essential \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Create working dir
WORKDIR /gait_age


# Install Python dependencies (pin versions to avoid source builds)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    scikit-learn==1.5.2 \
    scipy==1.11.4 \
    wandb \
    tf-models-official \
    opencv-python-headless \
    fastapi \
    uvicorn[standard] \
    python-multipart \
    pandas \
    joblib \
    xgboost==3.0.5


# Copy source files into container
COPY ./gait_age /gait_age
COPY app.py /gait_age/app.py
COPY vid_to_frames.py /gait_age/vid_to_frames.py
COPY training_result/ /training_result/
EXPOSE 8005

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8005"]

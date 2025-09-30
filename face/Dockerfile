# Use an official CUDA base image with Python
#FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04
# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3-venv \
    python3-dev \
    git \
    ffmpeg \
    libsm6 \
    libxext6 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create symlink for python
RUN ln -s /usr/bin/python3.10 /usr/bin/python

# Set workdir
WORKDIR /app


# Copy MiVOLO project code
COPY . /app

# Install Python dependencies
RUN pip install --upgrade pip
RUN pip install ./MiVOLO \
  --extra-index-url https://download.pytorch.org/whl/cu128

# Lines needed for modifications (can all be commented out if not wanted)
# Install nano on the container
RUN apt-get update && apt-get install -y nano


# Always update interface to newest version when building container
COPY app.py /app/app.py

#reinstall mivolo (if anything was changed
#RUN pip install -e /app/MiVOLO 

# Expose port for FastAPI service
EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

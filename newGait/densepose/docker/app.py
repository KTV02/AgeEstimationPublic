from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
import os
import uuid
import shutil
import subprocess
import glob
import tempfile
import zipfile
import tarfile
from PIL import Image

CONFIG = "/detectron2/projects/DensePose/configs/densepose_rcnn_R_50_FPN_s1x_legacy.yaml"
MODEL = "/detectron2/model_final_d366fa.pkl"
SCRIPT = "/detectron2/projects/DensePose/apply_net.py"
OUTPUT_DIR = "/tmp/densepose_output/"

app = FastAPI()
os.makedirs(OUTPUT_DIR, exist_ok=True)

def extract_archive(archive_path, extract_dir):
    if archive_path.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zip_ref:
            zip_ref.extractall(extract_dir)
    elif archive_path.endswith(".tar") or archive_path.endswith(".tar.gz") or archive_path.endswith(".tgz"):
        with tarfile.open(archive_path, "r:*") as tar_ref:
            tar_ref.extractall(extract_dir)
    else:
        raise ValueError("Unsupported archive format")

@app.post("/infer")
async def infer(archive: UploadFile = File(...)):
    # Setup unique temp workspace
    task_id = str(uuid.uuid4())
    workspace = f"/tmp/{task_id}"
    input_dir = os.path.join(workspace, "input")
    os.makedirs(input_dir, exist_ok=True)

    # Save archive to disk
    archive_path = os.path.join(workspace, archive.filename)
    with open(archive_path, "wb") as f:
        f.write(await archive.read())

    # Extract all images
    extract_archive(archive_path, input_dir)

    # Create output dir
    task_output_dir = os.path.join(workspace, "output")
    os.makedirs(task_output_dir, exist_ok=True)

    # Find and process all image files
    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        image_paths.extend(glob.glob(os.path.join(input_dir, "**", ext), recursive=True))

    if not image_paths:
        shutil.rmtree(workspace)
        return {"error": "No images found in archive"}

    for img_path in image_paths:
        try:
            # Convert image to RGB JPEG to ensure compatibility
            img = Image.open(img_path).convert("RGB")
            img_uuid = str(uuid.uuid4())
            jpg_path = os.path.join(input_dir, f"{img_uuid}.jpg")
            img.save(jpg_path, "JPEG")

            # Output path
            output_path = os.path.join(task_output_dir, f"{img_uuid}.png")

            # Call DensePose
            cmd = [
                "python", SCRIPT, "show",
                CONFIG, MODEL, jpg_path,
                "dp_segm", "--output", output_path
            ]
            subprocess.run(cmd, check=True)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

    # Archive all output
    zip_output_path = os.path.join(workspace, "results.zip")
    with zipfile.ZipFile(zip_output_path, "w") as zipf:
        for file in glob.glob(os.path.join(task_output_dir, "*.png")):
            arcname = os.path.basename(file)
            zipf.write(file, arcname=arcname)

    return FileResponse(zip_output_path, filename="densepose_results.zip", media_type="application/zip")

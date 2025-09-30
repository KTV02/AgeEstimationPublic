import os
import cv2
import zipfile
import tarfile
import shutil
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from subprocess import run
from ultralytics import YOLO
import glob

app = FastAPI()

# Constants
INPUT_DIR = "/workspace/gmflow/input"
OUTPUT_DIR = "/workspace/gmflow/output"
CROPPED_DIR = os.path.join(OUTPUT_DIR, "cropped")
SILHOUETTE_DIR = os.path.join(OUTPUT_DIR, "silhouette")
TEMP_UPLOAD_PATH = "/workspace/gmflow/uploaded_archive"
GMFLOW_CKPT = "/workspace/gmflow/gmflow_sintel-0c07dcb3.pth"

# YOLO model
yolo_model = YOLO("yolov8n-seg.pt")

# Ensure directories exist
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CROPPED_DIR, exist_ok=True)
os.makedirs(SILHOUETTE_DIR, exist_ok=True)
os.makedirs(os.path.dirname(TEMP_UPLOAD_PATH), exist_ok=True)


def extract_archive_to_input(archive_path):
    # Clear INPUT_DIR
    for f in os.listdir(INPUT_DIR):
        fp = os.path.join(INPUT_DIR, f)
        if os.path.isdir(fp):
            shutil.rmtree(fp)
        else:
            os.remove(fp)

    extracted_files = []

    if archive_path.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zip_ref:
            for member in zip_ref.namelist():
                if member.endswith("/"):
                    continue
                filename = os.path.basename(member)
                if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                target_path = os.path.join(INPUT_DIR, filename)
                with zip_ref.open(member) as source, open(target_path, "wb") as target:
                    shutil.copyfileobj(source, target)
                    extracted_files.append(filename)

    elif archive_path.endswith(".tar") or archive_path.endswith(".tar.gz"):
        with tarfile.open(archive_path, "r:*") as tar_ref:
            for member in tar_ref.getmembers():
                if not member.isfile():
                    continue
                filename = os.path.basename(member.name)
                if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                target_path = os.path.join(INPUT_DIR, filename)
                with tar_ref.extractfile(member) as source, open(target_path, "wb") as target:
                    shutil.copyfileobj(source, target)
                    extracted_files.append(filename)
    else:
        raise ValueError("Unsupported archive format (only .zip or .tar supported)")

    if not extracted_files:
        raise ValueError("No image files found in archive.")

    print("Extracted files:", extracted_files)


@app.post("/infer")
def infer(file: UploadFile = File(...)):
    # Use a consistent temporary path to store archive
    upload_suffix = os.path.splitext(file.filename)[1].lower()
    saved_path = TEMP_UPLOAD_PATH + upload_suffix

    with open(saved_path, "wb") as f:
        f.write(file.file.read())

    # Extract input images
    try:
        extract_archive_to_input(saved_path)
    except Exception as e:
        return {"error": str(e)}

    # Clear old outputs
    for f in os.listdir(CROPPED_DIR):
        os.remove(os.path.join(CROPPED_DIR, f))
    for f in os.listdir(SILHOUETTE_DIR):
        os.remove(os.path.join(SILHOUETTE_DIR, f))

    # Run GMFlow
    cmd = [
        "python3", "main.py",
        "--inference_dir", INPUT_DIR,
        "--output_path", OUTPUT_DIR,
        "--resume", GMFLOW_CKPT
    ]
    result = run(cmd, capture_output=True, text=True)
    print("GMFlow STDOUT:", result.stdout)
    print("GMFlow STDERR:", result.stderr)

    flow_imgs = glob.glob(os.path.join(OUTPUT_DIR, "*_flow.png"))
    cropped_paths = []
    silhouette_paths = []

    for flow_path in flow_imgs:
        base = os.path.basename(flow_path).replace("_flow.png", "")
        orig_path = os.path.join(INPUT_DIR, f"{base}.png")
        if not os.path.exists(orig_path):
            continue

        results = yolo_model(orig_path)
        if results[0].masks is None or len(results[0].masks.data) == 0:
            continue

        # Use the first person mask
        mask = results[0].masks.data[0].cpu().numpy()
        mask = (mask * 255).astype(np.uint8)

        # Load flow image
        flow_img = cv2.imread(flow_path)

        # Resize mask to match flow image if necessary
        if mask.shape != flow_img.shape[:2]:
            mask = cv2.resize(mask, (flow_img.shape[1], flow_img.shape[0]), interpolation=cv2.INTER_NEAREST)

        # Apply segmentation mask (GMFlow + mask)
        masked_flow = np.zeros_like(flow_img)
        for c in range(3):
            masked_flow[:, :, c] = flow_img[:, :, c] * (mask > 0)

        # Save cropped GMFlow image
        crop_path = os.path.join(CROPPED_DIR, f"{base}_cropped_flow.png")
        cv2.imwrite(crop_path, masked_flow)
        cropped_paths.append(crop_path)

        # Create and save silhouette image
        silhouette_img = np.zeros_like(flow_img)
        silhouette_img[mask > 0] = (255, 255, 255)
        silhouette_path = os.path.join(SILHOUETTE_DIR, f"{base}_silhouette.png")
        cv2.imwrite(silhouette_path, silhouette_img)
        silhouette_paths.append(silhouette_path)

    if not cropped_paths and not silhouette_paths:
        return {
            "error": "No output images were generated",
            "gmflow_stdout": result.stdout,
            "gmflow_stderr": result.stderr
        }

    # Package results
    zip_path = os.path.join(OUTPUT_DIR, "cropped_results.zip")
    with zipfile.ZipFile(zip_path, "w") as zipf:
        for img_path in cropped_paths:
            zipf.write(img_path, arcname=os.path.join("cropped", os.path.basename(img_path)))
        for img_path in silhouette_paths:
            zipf.write(img_path, arcname=os.path.join("silhouette", os.path.basename(img_path)))

    return FileResponse(zip_path, media_type="application/zip", filename="cropped_results.zip")

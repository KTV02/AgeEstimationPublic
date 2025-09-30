#!/usr/bin/env python3
import os
import shutil
import tempfile
import zipfile
import subprocess
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
import glob
import cv2

app = FastAPI()

FRAMES_SCRIPT = "vid_to_frames.py"
INFERENCE_SCRIPT = "scripts/inference_boosted.py"

GMFLOW_URL    = "http://gmyolo:8009/infer"
DENSEPOSE_URL = "http://densepose:8008/infer"
ALPHAPOSE_URL = "http://alphapose:8010/infer"

INFERENCE_OUTPUT = "boosted_predictions.csv"

# --- knobs ---
MIN_FRAMES_REQUIRED = 20   # aligned with MoViNet default num_frames
VALID_VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")

def rename_images_sequentially(folder):
    images = sorted(glob.glob(os.path.join(folder, "*.png")))
    for i, img_path in enumerate(images):
        new_name = f"{i+1:03d}.png"
        os.rename(img_path, os.path.join(folder, new_name))

def is_video(fname: str) -> bool:
    return fname.lower().endswith(VALID_VIDEO_EXTS)

def count_frames(video_path: str) -> int:
    """Return integer frame count; 0 if unknown/unreadable."""
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return 0
        # Some containers have reliable CAP_PROP_FRAME_COUNT
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        # Fallback: brute force (avoid for long clips)
        if total <= 0:
            total = 0
            for _ in range(1000000):
                ok, _ = cap.read()
                if not ok:
                    break
                total += 1
        cap.release()
        return total
    except Exception:
        return 0

def select_longest_video(root_dir: str):
    """
    Scan all patient/person folders. Return (patient_name, video_path, frames)
    for the single longest video. If none, return (None, None, 0).
    """
    candidates = []
    for d in os.listdir(root_dir):
        pdir = os.path.join(root_dir, d)
        if not os.path.isdir(pdir):
            continue
        name_l = d.lower()
        if not (name_l.startswith("patient") or name_l.startswith("person")):
            continue
        videos = [f for f in os.listdir(pdir) if is_video(f)]
        for vf in videos:
            vp = os.path.join(pdir, vf)
            nframes = count_frames(vp)
            candidates.append((d, vp, nframes))
    if not candidates:
        return None, None, 0
    # Pick the one with the greatest frame count; tie-break by file size
    candidates.sort(key=lambda t: (t[2], os.path.getsize(t[1]) if os.path.exists(t[1]) else 0), reverse=True)
    return candidates[0]

@app.post("/predict")
async def predict(folder: UploadFile = File(...)):
    tmp_dir = tempfile.mkdtemp()
    zip_path = os.path.join(tmp_dir, folder.filename)

    # Save upload
    with open(zip_path, "wb") as f:
        f.write(await folder.read())
    await folder.close()

    # Extract upload
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(tmp_dir)
    except zipfile.BadZipFile:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return JSONResponse(status_code=400, content={"error": "Uploaded file is not a valid ZIP"})

    # --- choose exactly one video: the longest across all detected persons ---
    patient, video_path, nframes = select_longest_video(tmp_dir)
    if not video_path:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return JSONResponse(status_code=422, content={"error": "No valid patient/person folder with a readable video was found in the archive."})

    if nframes < MIN_FRAMES_REQUIRED:
        # Early, graceful exit (no 500). 
        msg = f"Selected longest video is too short: only {nframes} frames in {video_path} (need >= {MIN_FRAMES_REQUIRED})."
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return JSONResponse(status_code=422, content={"error": msg, "patient": patient})

    frames_dir = os.path.join(tmp_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    # prepare per-modality roots for the single selected patient
    output_dir = os.path.join(tmp_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    alphapose_csv_root = os.path.join(tmp_dir, "alphapose_csv")
    os.makedirs(alphapose_csv_root, exist_ok=True)

    # --- Extract frames for GMFlow/DensePose ---
    frame_output_path = os.path.join(frames_dir, patient)
    os.makedirs(frame_output_path, exist_ok=True)

    try:
        subprocess.run([
            "python3", FRAMES_SCRIPT,
            "--input_dir", os.path.dirname(video_path),
            "--output_dir", frame_output_path
        ], check=True)
    except subprocess.CalledProcessError as e:
        # Don’t crash the whole request
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return JSONResponse(
            status_code=422,
            content={"error": "Frame extraction failed (possibly too short or unreadable).",
                     "detail": str(e),
                     "patient": patient,
                     "video_path": video_path}
        )

    # Build frames ZIP for GMFlow/DensePose
    input_folder = frame_output_path
    imgs = sorted([x for x in os.listdir(input_folder) if x.lower().endswith((".png", ".jpg", ".jpeg"))])
    if not imgs:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return JSONResponse(status_code=422, content={"error": "No frames extracted from video.", "patient": patient})

    patient_zip = os.path.join(tmp_dir, f"{patient}.zip")
    with zipfile.ZipFile(patient_zip, "w") as zipf:
        for img in imgs:
            full_path = os.path.join(input_folder, img)
            zipf.write(full_path, arcname=img)

    # ───────────── GMFlow request ─────────────
    gmflow_zip = os.path.join(tmp_dir, f"{patient}_gmflow.zip")
    try:
        subprocess.run([
            "curl", "-X", "POST", GMFLOW_URL,
            "-F", f"file=@{patient_zip}",
            "--output", gmflow_zip,
            "--fail", "--silent", "--show-error"
        ], check=True)
    except subprocess.CalledProcessError as e:
        # proceed without GMFlow (silently degrade)
        print(f"[GMFlow] Request failed for {patient}: {e}")

    if os.path.exists(gmflow_zip) and os.path.getsize(gmflow_zip) >= 1000:
        try:
            with zipfile.ZipFile(gmflow_zip, "r") as zip_ref:
                for name in zip_ref.namelist():
                    if name.startswith("cropped/"):
                        dst = os.path.join(tmp_dir, "optical_flow", patient)
                    elif name.startswith("silhouette/"):
                        dst = os.path.join(tmp_dir, "silhouette", patient)
                    else:
                        continue
                    os.makedirs(dst, exist_ok=True)
                    zip_ref.extract(name, tmp_dir)
                    shutil.move(os.path.join(tmp_dir, name),
                                os.path.join(dst, os.path.basename(name)))
        except zipfile.BadZipFile:
            print(f"[GMFlow] Bad ZIP for patient: {patient}")

    # ───────────── DensePose request ─────────────
    densepose_zip = os.path.join(tmp_dir, f"{patient}_densepose.zip")
    try:
        subprocess.run([
            "curl", "-X", "POST", DENSEPOSE_URL,
            "-F", f"archive=@{patient_zip}",
            "--output", densepose_zip,
            "--fail", "--silent", "--show-error"
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"[DensePose] Request failed for {patient}: {e}")

    if os.path.exists(densepose_zip) and os.path.getsize(densepose_zip) >= 1000:
        try:
            with zipfile.ZipFile(densepose_zip, "r") as zip_ref:
                dst = os.path.join(tmp_dir, "semantic_segmentation", patient)
                os.makedirs(dst, exist_ok=True)
                zip_ref.extractall(dst)
        except zipfile.BadZipFile:
            print(f"[DensePose] Bad ZIP file for patient: {patient}")

    # ───────────── AlphaPose request (video in → zip out) ─────────────
    alphapose_zip = os.path.join(tmp_dir, f"{patient}_alphapose.zip")
    try:
        subprocess.run([
            "curl", "-X", "POST", ALPHAPOSE_URL,
            "-F", f"file=@{video_path}",
            "--output", alphapose_zip,
            "--fail", "--silent", "--show-error"
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"[AlphaPose] Request failed for {patient}: {e}")

    if os.path.exists(alphapose_zip) and os.path.getsize(alphapose_zip) >= 1000:
        try:
            with zipfile.ZipFile(alphapose_zip, "r") as zip_ref:
                for name in zip_ref.namelist():
                    if name.endswith(".csv"):
                        dst_csv_dir = alphapose_csv_root
                        os.makedirs(dst_csv_dir, exist_ok=True)
                        zip_ref.extract(name, tmp_dir)
                        shutil.move(os.path.join(tmp_dir, name),
                                    os.path.join(dst_csv_dir, f"{patient}.csv"))
                    elif name.startswith("vis/") and not name.endswith("/"):
                        dst_vis = os.path.join(output_dir, "images", "alphapose", patient)
                        os.makedirs(dst_vis, exist_ok=True)
                        zip_ref.extract(name, tmp_dir)
                        shutil.move(os.path.join(tmp_dir, name),
                                    os.path.join(dst_vis, os.path.basename(name)))
        except zipfile.BadZipFile:
            print(f"[AlphaPose] Bad ZIP for patient: {patient}")

    # Renaming only for the image-based modalities that the MoViNet submodels expect
    for modality in ["optical_flow", "silhouette", "semantic_segmentation"]:
        folder = os.path.join(tmp_dir, modality, patient)
        if os.path.isdir(folder):
            rename_images_sequentially(folder)

    # Run fused inference (expects the three image dirs + alphapose_csv/)
    try:
        subprocess.run([
            "python3", INFERENCE_SCRIPT,
            "--data_dir", tmp_dir,
            "--model_dir", "/training_result",
            "--output_csv", os.path.join(output_dir, INFERENCE_OUTPUT)
        ], check=True)
    except subprocess.CalledProcessError as e:
        # If inference fails, return a readable error rather than 500
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return JSONResponse(
            status_code=500,
            content={"error": "Fusion inference failed.", "detail": str(e)}
        )

    # Collect mid-sequence demo images for each image modality
    for modality in ["optical_flow", "silhouette", "semantic_segmentation"]:
        folder = os.path.join(tmp_dir, modality, patient)
        if not os.path.isdir(folder):
            continue
        imgs = sorted([f for f in os.listdir(folder) if f.endswith(".png")])
        if not imgs:
            continue
        mid = len(imgs) // 2
        demo_imgs = imgs[max(0, mid-2):mid+3]
        dest = os.path.join(output_dir, "images", modality, patient)
        os.makedirs(dest, exist_ok=True)
        for img in demo_imgs:
            shutil.copy(os.path.join(folder, img), os.path.join(dest, img))

    # Zip final outputs
    zip_output = os.path.join(tmp_dir, "result.zip")
    with zipfile.ZipFile(zip_output, "w") as zipf:
        for root, _, files in os.walk(output_dir):
            for f in files:
                abs_f = os.path.join(root, f)
                rel_f = os.path.relpath(abs_f, output_dir)
                zipf.write(abs_f, rel_f)

    # Success – single-patient result
    resp = FileResponse(zip_output, filename="results.zip")
    # No tmp cleanup so the FileResponse can stream; caller/container lifecycle will clean /tmp eventually
    return resp

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import FileResponse, JSONResponse
import os, io, uuid, zipfile, shutil, json, subprocess, time, signal
from pathlib import Path
import csv
import mimetypes
import glob  # ← used to find vis images

app = FastAPI()

# Paths inside the image
ALPHAPOSE_DIR = "/build/AlphaPose"          # symlinked to /AlphaPose by Dockerfile
MODEL_CFG     = "/app/model/256x192_res50_lr1e-3_2x-dcn-combined.yaml"
MODEL_CKPT    = "/app/model/multi_domain_fast50_dcn_combined_256x192.pth"

# Scratch space
BASE_TMP = Path("/tmp/alphapose_jobs")
BASE_TMP.mkdir(parents=True, exist_ok=True)

def _is_zip(file_path: Path) -> bool:
    if file_path.suffix.lower() == ".zip":
        return True
    # also try by header
    try:
        with zipfile.ZipFile(file_path, "r") as z:
            z.infolist()
        return True
    except Exception:
        return False

def _write_upload(tmp_dir: Path, up: UploadFile) -> Path:
    dst = tmp_dir / up.filename
    with open(dst, "wb") as f:
        f.write(up.file.read())
    return dst

def _safe_name(stem: str) -> str:
    # normalize to something friendly for filenames
    s = stem.strip().replace(" ", "_")
    return "".join(ch for ch in s if ch.isalnum() or ch in ("_", "-", ".")) or "sample"

def _alphapose_cmd_for_input(input_path: Path, out_dir: Path, is_zip: bool) -> list:
    base = [
        "python3", "scripts/demo_inference.py",
        "--cfg", MODEL_CFG,
        "--checkpoint", MODEL_CKPT,
        "--outdir", str(out_dir),
        "--sp",                  # single-process dataloader
        "--save_img",            # render frames
        "--vis_fast",            # faster vis
     #   "--pose_track",          # enable tracking for person_id
    ]
    if is_zip:
        # unzip -> frames dir
        frames_dir = out_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(input_path, "r") as z:
            z.extractall(frames_dir)
        # Some zips have nested folder; flatten to the actual images
        # If frames_dir has a single subdir and no images at top-level, descend
        subdirs = [p for p in frames_dir.iterdir() if p.is_dir()]
        image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        if not any(p.suffix.lower() in image_exts for p in frames_dir.iterdir()) and len(subdirs) == 1:
            inner = subdirs[0]
            # move inner content up
            for p in inner.iterdir():
                shutil.move(str(p), frames_dir / p.name)
            inner.rmdir()
        return base + ["--indir", str(frames_dir)]
    else:
        return base + ["--video", str(input_path)]

def _json_to_csv(json_path: Path, csv_path: Path):
    """
    Convert AlphaPose 'alphapose-results.json' format to a flat CSV:
    columns: frame,index,keypoint,x,y,score,person_id
    - frame: 0-based frame index (or taken from 'image_id' if present)
    - keypoint: 0..(K-1)
    - x,y,score: floats from 'keypoints'
    - person_id: 'idx' if present, else 0
    """
    if not json_path.exists():
        raise FileNotFoundError(f"AlphaPose result not found: {json_path}")

    with open(json_path, "r") as f:
        data = json.load(f)

    # AlphaPose outputs:
    # [
    #   {
    #     "image_id": "000000000000.jpg" or int,
    #     "category_id": 1,
    #     "keypoints": [x1,y1,score1, x2,y2,score2, ...],
    #     "score": <person score>,
    #     "idx": <tracking id>   # sometimes present when pose_track enabled
    #   },
    #   ...
    # ]
    # There can be multiple persons per frame; image_id encodes the frame.
    #  parse frame index robustly:
    def parse_frame(image_id):
        if isinstance(image_id, int):
            return image_id
        # try to strip non-digits, or take stem if it's like "00000001.jpg"
        name = Path(str(image_id)).stem
        try:
            return int(name)
        except ValueError:
            # fallback: 0
            return 0

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "index", "keypoint", "x", "y", "score", "person_id"])
        for det in data:
            kps = det.get("keypoints", [])
            person_id = det.get("idx", 0)
            frame = parse_frame(det.get("image_id", 0))
            # kps are triplets (x,y,score)
            for i in range(0, len(kps), 3):
                kp_idx = i // 3
                x = kps[i]
                y = kps[i+1] if i+1 < len(kps) else 0.0
                s = kps[i+2] if i+2 < len(kps) else 0.0
                writer.writerow([frame, kp_idx, kp_idx, x, y, s, person_id])

@app.post("/infer")
async def infer(
    file: UploadFile = File(...),
    name: str = Form(None)
):
    job_id = str(uuid.uuid4())[:8]
    job_dir = BASE_TMP / job_id
    out_dir = job_dir / "out"
    job_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # derive a nice base name
    base_name = _safe_name(name or Path(file.filename).stem)
    input_path = job_dir / file.filename

    try:
        # Save upload (stream into disk)
        input_path = _write_upload(job_dir, file)

        # Determine input type and build command
        is_zip = _is_zip(input_path)
        cmd = _alphapose_cmd_for_input(input_path, out_dir, is_zip)

        # Prepare env (ensure AlphaPose modules discoverable)
        env = os.environ.copy()
        env["PYTHONPATH"] = ALPHAPOSE_DIR + ":" + env.get("PYTHONPATH", "")

        # Run AlphaPose
        proc = subprocess.Popen(
            cmd, cwd=ALPHAPOSE_DIR, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )

        # Stream logs 
        start = time.time()
        timeout_sec = 1800  # 30 minutes upper bound for long videos
        for line in proc.stdout:
            print(line.strip())
            # soft timeout check
            if (time.time() - start) > timeout_sec:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return JSONResponse(status_code=504, content={"error": "AlphaPose timed out"})

        ret = proc.wait()
        if ret != 0:
            return JSONResponse(status_code=500, content={"error": f"AlphaPose failed (exit {ret})"})

        # Convert JSON -> CSV
        json_path = out_dir / "alphapose-results.json"
        csv_path = out_dir / "alphapose.csv"
        _json_to_csv(json_path, csv_path)

        # Build ZIP: alphapose.csv + vis/ (5 evenly spaced images if present)
        zip_path = job_dir / f"{base_name}.zip"
        vis_dir = out_dir / "vis"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            # CSV
            if csv_path.exists():
                zf.write(csv_path, arcname="alphapose.csv")

            # Vis: pick 5 evenly spaced across all rendered images
            if vis_dir.is_dir():
                images = []
                for pat in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                    images.extend(glob.glob(str(vis_dir / pat)))
                images = sorted(images)
                if images:
                    n = len(images)
                    if n <= 5:
                        selected = images
                    else:
                        # pick 5 indices spanning [0, n-1]
                        idxs = sorted(set(int(round(i*(n-1)/4)) for i in range(5)))
                        selected = [images[i] for i in idxs]
                    for f in selected:
                        zf.write(f, arcname=f"vis/{Path(f).name}")

        return FileResponse(
            str(zip_path),
            media_type="application/zip",
            filename=f"{base_name}.zip"
        )

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        pass

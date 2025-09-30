# test_inference.py

from pathlib import Path
from multiInferenceNew import SessionConfig, InferenceSession

# --- Set up configuration for the model ---
cfg = SessionConfig(
    detector_weights="models/yolov8x_person_face.pt",     # path to your YOLOv8 weights
    checkpoint="models/mivolo_imbd.pth.tar",      # path to your MiVOLO model
    with_persons=True,
    disable_faces=False,
    draw=True,
    device="cuda:0"
)

# --- Start session (loads the model once) ---
session = InferenceSession(cfg)

# --- Run first inference on a single image ---
input_image = "data/utk/images/part2/15_1_0_20170117134420894.jpg"
output_dir1 = "output"
session.run(input_image, output_dir1)
print(f"✓ Inference complete for single image: {Path(input_image).name}")

# --- Run second inference on a folder of images ---
input_folder = "data/utk/images/small"
output_dir2 = "output"
session.run(input_folder, output_dir2)
print(f"✓ Inference complete for folder: {Path(input_folder).name}")

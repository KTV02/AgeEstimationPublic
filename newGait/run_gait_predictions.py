#Use this script to run the gait module seperately 

import os
import zipfile
import subprocess
from pathlib import Path

# Define the root folder containing multiple video subfolders
INPUT_ROOT = Path("/home/jonash/Dokumente/KTV02/feature_clips_hd/")
OUTPUT_ROOT = Path("./output")
OUTPUT_ROOT.mkdir(exist_ok=True)

def zip_folder(folder_path, zip_path):
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(folder_path):
            for file in files:
                abs_path = os.path.join(root, file)
                rel_path = os.path.relpath(abs_path, start=folder_path.parent)
                zipf.write(abs_path, arcname=rel_path)

def send_to_model(zip_path, output_path):
    curl_command = [
        "curl", "-X", "POST", "http://localhost:8005/predict",
        "-F", f"folder=@{zip_path}",
        "--output", output_path
    ]
    subprocess.run(curl_command, check=True)

# Loop over each folder in the root directory
for video_folder in INPUT_ROOT.iterdir():
    if not video_folder.is_dir():
        continue

    person_folders = [pf for pf in video_folder.iterdir()
                      if pf.is_dir() and (pf.name.lower().startswith("person_") or pf.name.lower().startswith("patient_"))]

    if not person_folders:
        print(f"No Person or Patient folder found in {video_folder}")
        continue

    for person_folder in person_folders:
        video_name = video_folder.name
        person_id = person_folder.name.split("_")[-1]
        zip_path = video_folder / f"{person_folder.name}.zip"
        output_zip_name = f"{video_name}_Person{person_id}_results.zip"
        output_zip_path = OUTPUT_ROOT / output_zip_name

        print(f"Zipping {person_folder} -> {zip_path}")
        zip_folder(person_folder, zip_path)

        print(f"Sending {zip_path} to gait model...")
        try:
            send_to_model(zip_path, output_zip_path)
            print(f"Saved results to {output_zip_path}")
        except subprocess.CalledProcessError as e:
            print(f"Failed to send {zip_path}: {e}")

        # Cleanup the intermediate zip
        if zip_path.exists():
            zip_path.unlink()

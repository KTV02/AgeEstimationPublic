import os
import cv2
import argparse

def extract_frames(video_path, output_dir, max_frames=30):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise IOError(f"❌ Failed to open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < max_frames:
        raise ValueError(f"⚠️ Video too short: only {total_frames} frames in {video_path}")

    # Start from the center segment
    start_frame = max(0, total_frames // 2 - max_frames // 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    saved = 0
    while saved < max_frames:
        success, frame = cap.read()
        if not success:
            break
        frame_filename = f"{saved+1:03d}.png"
        frame_path = os.path.join(output_dir, frame_filename)
        cv2.imwrite(frame_path, frame)
        saved += 1

    cap.release()
    print(f"✅ {saved} consecutive frames extracted from: {video_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Folder with patient video files")
    parser.add_argument("--output_dir", required=True, help="Root folder to save patient frame folders")
    parser.add_argument("--max_frames", type=int, default=30, help="Maximum number of frames to extract")
    args = parser.parse_args()

    for root, dirs, files in os.walk(args.input_dir):
        for file in sorted(files):
            if file.endswith((".mp4", ".avi", ".mov")):
                video_path = os.path.join(root, file)
                patient_id = os.path.basename(root)
                output_path = args.output_dir  #  structure already includes patient subfolder
                extract_frames(video_path, output_path, max_frames=args.max_frames)

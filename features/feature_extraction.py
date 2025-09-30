import gc
import cv2
import numpy as np
import os
import shutil
import subprocess
import json
import tempfile
import requests
import time
from datetime import datetime
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity
from panns_inference import AudioTagging, labels
from ultralytics import YOLO
from collections import defaultdict
from pyannote.audio import Pipeline
from pydub import AudioSegment
from pyannote.core import Annotation, Segment
from moviepy import VideoFileClip
import torch
from syncnet import SyncNet_color
from utils import process_slices, resize_frames
import librosa
import zipfile
import os
import requests
import pandas as pd
from glob import glob


# initialize PANNs model for audio tagging
panns_model = AudioTagging(checkpoint_path=None, device="cuda")
# load the model for face detection and analysis
face_analyzer = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider'])
face_analyzer.prepare(ctx_id=0)
# mp_face_detection = mp.solutions.face_detection
# mp_drawing = mp.solutions.drawing_utils

# load the model for lipsync scoring
sync_model = SyncNet_color()
checkpoint = torch.load('lipsync_expert.pth', map_location='cpu')
sync_model.load_state_dict(checkpoint["state_dict"])
sync_model.eval()


def save_speakers(audio_path, diarization, output_path = "data/audios/"):
    audio = AudioSegment.from_wav(audio_path)
    segments = {}
    index = 1
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        # pydub does things in milliseconds
        start = int(turn.start * 1000)
        end = int(turn.end * 1000)
        # filter out segments that are too short
        # if end - start < 1000:
        #     continue
        segment = audio[start:end]

        if speaker not in segments:
            segments[speaker] = segment
        else:
            # don't just concatenate, just index it
            # segments[speaker + f'_{index}'] = segment
            # index +=1
            segments[speaker] += segment

    # save segments
    for speaker, seg in segments.items():
        seg.export(f"{output_path}speaker_{speaker}.wav", format="wav")


def is_speech_dominant(audio_array, threshold=0.3):
    """
    Returns True if speech is more dominant than music or singing.
    """
    if audio_array.ndim == 1:
        audio_array = audio_array[None, :]  # batch dimension

    clipwise_output, _ = panns_model.inference(audio_array)
    clipwise_output = clipwise_output[0]  # (classes_num,)

    # Get label indexes
    speech_idx = labels.index("Speech")
    music_idx = labels.index("Music")
    singing_idx = labels.index("Singing")

    speech_prob = clipwise_output[speech_idx]
    music_prob = clipwise_output[music_idx]
    singing_prob = clipwise_output[singing_idx]

    print(f"[PANNs] Speech: {speech_prob:.3f}, Music: {music_prob:.3f}, Singing: {singing_prob:.3f}")

    return speech_prob > max(music_prob, singing_prob) and speech_prob > threshold

def group_speaker_turns(diarization, max_gap=2.0):
    """
    Groups speaker turns in `diarization` and returns a new Annotation
    with only the longest group (in duration) per speaker.
    """
    grouped_annotation = Annotation()

    speaker_segments = {}
    for segment, _, label in diarization.itertracks(yield_label=True):
        speaker_segments.setdefault(label, []).append(segment)

    for speaker, segments in speaker_segments.items():
        sorted_segments = sorted(segments, key=lambda s: s.start)
        groups = []
        current_group = []

        for seg in sorted_segments:
            if not current_group:
                current_group.append(seg)
            else:
                prev_seg = current_group[-1]
                if seg.start - prev_seg.end <= max_gap:
                    current_group.append(seg)
                else:
                    groups.append(current_group)
                    current_group = [seg]
        if current_group:
            groups.append(current_group)

        def group_duration(g): return sum(s.end - s.start for s in g)
        best_group = max(groups, key=group_duration)

        merged_segment = Segment(best_group[0].start, best_group[-1].end)
        grouped_annotation[merged_segment] = speaker

    return grouped_annotation

def filter_diarization(diarization, min_length):
    filtered = Annotation()
    for segment, track, label in diarization.itertracks(yield_label=True):
        duration = segment.end - segment.start
        if duration >= min_length:
            filtered[segment, track] = label
    return filtered

def sharpness(image):
    return cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()

def compute_lipsync_score_syncnet(face_frames: list[np.ndarray], audio: np.ndarray, sr: int = 16000) -> float:
    """
    Computes lip-sync score using SyncNet for a sequence of face frames and matching audio.
    
    Args:
        face_frames: List of cropped RGB frames of one person.
        audio: Audio waveform (numpy array) for the speech segment.
        sr: Sample rate (should be 16kHz).
    
    Returns:
        Mean lip-sync score (higher = better match).
    """
    if len(face_frames) < 5:
        return 0.0  # not enough frames

    face_frames_resized = np.array(resize_frames(face_frames))
    video_slices, audio_slices = process_slices(face_frames_resized, audio)

    if len(video_slices) == 0 or len(audio_slices) == 0:
        return 0.0

    scores = []
    with torch.no_grad():
        for vid, aud in zip(video_slices, audio_slices):
            audio_embedding, face_embedding = sync_model(aud[None, None, :], vid[None, :])
            distance = torch.nn.functional.cosine_similarity(audio_embedding, face_embedding)
            scores.append(distance.item())

    return float(np.mean(scores))

def mask_background_faces_yolo(frame: np.ndarray, model: YOLO, min_conf=0.3, mode='blur', expand_ratio=0.3) -> np.ndarray:
    """
    Masks all faces except the main one in a frame, expanding the mask area slightly
    but ensuring it doesn't overlap the main face.

    Args:
        frame (np.ndarray): Input RGB frame.
        model (YOLO): Preloaded YOLO face detection model.
        min_conf (float): Minimum confidence threshold.
        mode (str): 'blur' to blur, 'black' to blackout background faces.
        expand_ratio (float): How much to expand background face boxes (e.g., 0.2 = 20%).

    Returns:
        np.ndarray: Frame with background faces masked.
    """
    h, w, _ = frame.shape
    results = model(frame, device='cuda', verbose=False)[0]

    if results.boxes is None or len(results.boxes) == 0:
        return frame

    scores = results.boxes.conf.cpu().numpy()
    coords = results.boxes.xyxy.cpu().numpy()

    # Filter by confidence
    valid = scores >= min_conf
    coords = coords[valid]

    if len(coords) <= 1:
        return frame  # Only one face

    # Find main face (largest bbox area)
    areas = (coords[:, 2] - coords[:, 0]) * (coords[:, 3] - coords[:, 1])
    main_idx = areas.argmax()
    main_box = coords[main_idx].astype(int)

    output = frame.copy()

    for i, box in enumerate(coords.astype(int)):
        if i == main_idx:
            continue

        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1

        # Expand box
        dx = int(width * expand_ratio)
        dy = int(height * expand_ratio)

        x1e = max(0, x1 - dx)
        y1e = max(0, y1 - dy)
        x2e = min(w, x2 + dx)
        y2e = min(h, y2 + dy)

        # Check overlap with main face
        ix1 = max(x1e, main_box[0])
        iy1 = max(y1e, main_box[1])
        ix2 = min(x2e, main_box[2])
        iy2 = min(y2e, main_box[3])

        overlap_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if overlap_area > 0:
            continue  # Skip masking if it would occlude main face

        face_roi = output[y1e:y2e, x1e:x2e]
        if mode == 'black':
            output[y1e:y2e, x1e:x2e] = 0
        elif mode == 'blur':
            blur = cv2.GaussianBlur(face_roi, (21, 21), 30)
            output[y1e:y2e, x1e:x2e] = blur
        else:
            raise ValueError(f"Unknown mode '{mode}'. Use 'blur' or 'black'.")

    return output


def track_persons_in_video(video_path, model_path="yolo11m.pt", show_tracking=False):
    """
    This method tracks all persons in a video and returns a dictionary with 
    the best frame of each person alongside with the sharpness score
    """
    model = YOLO(model_path, verbose=False)


    cap = cv2.VideoCapture(video_path)

    # tracks = []
    track_history = defaultdict(lambda: [])

    while cap.isOpened():
        success, frame = cap.read()

        if success:

            # results = model.track(frame, persist=True, device='cuda', classes=[0])  # only track persons
            results = model.track(frame, persist=True, device='cuda', classes=[0], iou=0.2, half=True)
            # results = model.track(frame, persist=True)
            # print(results)
            if results[0].boxes and results[0].boxes.is_track:
                boxes = results[0].boxes.xywh.cpu()

                track_ids = results[0].boxes.id.int().cpu().tolist()
                cls_ids = results[0].boxes.cls.int().cpu().tolist()
                confidences = results[0].boxes.conf.float().cpu().tolist()
                for box, track_id, cls_id, conf in zip(boxes, track_ids, cls_ids, confidences):
                    class_name = results[0].names[cls_id]
                    if class_name != 'person':
                        continue  # skip non-persons

                    x, y, w, h = box # x, y are center points of the box
                    x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2  
                    # conf = float(box.conf)
                    if conf < 0.6:
                        continue
                    
                    track = track_history[track_id]
                    
                    # x1, y1, x2, y2 = map(int, box) # convert box bounds to integers
                    x1, y1, x2, y2 = map(int, [x1, y1, x2, y2]) # convert box bounds to integers

                    crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                    score = sharpness(crop) + ((x2 - x1) * (y2 - y1)) / 100

                    # create black background
                    masked_frame = np.zeros_like(frame)

                    # insert the cropped person into the same position in the black frame
                    masked_frame[y1:y2, x1:x2] = frame[y1:y2, x1:x2]

                    # track.append((crop, score))  # cropped person
                    masked_frame_rgb = cv2.cvtColor(masked_frame, cv2.COLOR_BGR2RGB)
                    track.append((crop, score, masked_frame_rgb))
        else:
            break

    cap.release()
    if show_tracking:
        cv2.destroyAllWindows()

    return track_history


def pick_best_frames_if(track_history, min_det_score=0.6, max_yaw_threshold=45.0):

    best_frames = {}

    for track_id, frames in track_history.items():
        best_face_frame = None
        best_score = -1

        for frame, _, _ in frames:
            faces = face_analyzer.get(frame[..., ::-1])  # BGR expected

            if not faces:
                continue

            # pick best face in this frame
            for face in faces:
                det_score = face['det_score']
                yaw = abs(face['pose'][0])  # yaw in degrees

                if det_score >= min_det_score and yaw <= max_yaw_threshold:
                    if det_score > best_score:
                        best_face_frame = frame
                        best_score = det_score

        if best_face_frame is not None:
            best_frames[track_id] = (best_face_frame, best_score)
        else:
            # fallback to sharpest frame (first one sorted)
            print(f"[Track {track_id}] No face passed filter — fallback to sharpest.")
            sharpest_frame, sharpest_score, _ = sorted(frames, key=lambda x: x[1], reverse=True)[0]
            best_frames[track_id] = (sharpest_frame, sharpest_score)

    return best_frames


def remove_non_faces_yolo(frames_dict, yolo_face_model=None, min_conf=0.3):
    if yolo_face_model is None:
        yolo_face_model = YOLO("yolov12n-face.pt", verbose=False)

    list_frames = []
    filtered_frames = {}

    for track_id, (frame, score) in frames_dict.items():
        result = yolo_face_model(frame, device="cuda")[0]
        if result.boxes is not None and len(result.boxes) > 0:
            # Check confidence threshold
            scores = result.boxes.conf.cpu().numpy()
            if max(scores) >= min_conf:
                filtered_frames[track_id] = (frame, score)
                list_frames.append(frame)
            else:
                print(f"Track {track_id} skipped: max score {max(scores):.2f} < {min_conf}")
        else:
            print(f"Track {track_id} skipped: no face detected.")

    return list_frames, filtered_frames

def remove_non_faces_if(frames_dict, min_det_score=0.4):
    """
    Filters out frames where InsightFace cannot detect a face (or confidence too low).
    """
    list_frames = []
    filtered_frames = {}

    for track_id, (frame, score) in frames_dict.items():
        faces = face_analyzer.get(frame[..., ::-1])  # BGR expected
        if not faces:
            print(f"Track {track_id} skipped: no face detected.")
            continue

        if any(face['det_score'] >= min_det_score for face in faces):
            filtered_frames[track_id] = (frame, score)
            list_frames.append(frame)
        else:
            print(f"Track {track_id} skipped: all faces below det_score {min_det_score}.")

    return list_frames, filtered_frames

# def crop_faces_yolo_batched(frames: list[np.ndarray], model: YOLO, min_conf=0.3):
#     cropped_frames = []
#     cr_prev = None

#     # run batched inference
#     results_list = model(frames, device='cuda', verbose=False)
#     num_valid_frames = len(frames)
#     for idx, results in enumerate(results_list):
#         if results.boxes is None or len(results.boxes) == 0:
#             print(f"[YOLO] No face in frame {idx}")
#             num_valid_frames -= 1
#             if cr_prev is not None:
#                 cropped_frames.append(cr_prev)
#             continue

#         scores = results.boxes.conf.cpu().numpy()
#         coords = results.boxes.xyxy.cpu().numpy()

#         best_idx = scores.argmax()
#         if scores[best_idx] < min_conf:
#             print(f"[YOLO] Low confidence face in frame {idx}")
#             if cr_prev is not None:
#                 cropped_frames.append(cr_prev)
#             continue

#         x1, y1, x2, y2 = map(int, coords[best_idx])
#         crop = frames[idx][y1:y2, x1:x2]
#         cropped_frames.append(crop)
#         cr_prev = crop

#     return cropped_frames, num_valid_frames

def crop_faces_yolo_batched(frames: list[np.ndarray], model: YOLO, min_conf=0.3, batch_size=32):
    cropped_frames = []
    cr_prev = None
    num_valid_frames = 0

    # split frames into batches
    for i in range(0, len(frames), batch_size):
        batch = frames[i:i + batch_size]

        try:
            results_list = model(batch, device='cuda', verbose=False)
        except Exception as e:
            print(f"[YOLO] Inference failed on batch {i//batch_size}: {e}")
            continue

        for j, results in enumerate(results_list):
            frame_idx = i + j  # absolute index
            if results.boxes is None or len(results.boxes) == 0:
                print(f"[YOLO] No face in frame {frame_idx}")
                if cr_prev is not None:
                    cropped_frames.append(cr_prev)
                continue

            scores = results.boxes.conf.cpu().numpy()
            coords = results.boxes.xyxy.cpu().numpy()
            areas = (coords[:, 2] - coords[:, 0]) * (coords[:, 3] - coords[:, 1])
            best_idx = areas.argmax()

            # best_idx = scores.argmax()
            if scores[best_idx] < min_conf:
                print(f"[YOLO] Low confidence face in frame {frame_idx} ({scores[best_idx]:.2f})")
                if cr_prev is not None:
                    cropped_frames.append(cr_prev)
                continue

            x1, y1, x2, y2 = map(int, coords[best_idx])
            crop = batch[j][y1:y2, x1:x2]
            cropped_frames.append(crop)
            cr_prev = crop
            num_valid_frames += 1

    return cropped_frames, num_valid_frames


def crop_face_from_frame_yolo(frame, model, min_conf=0.3):
    """
    Detect and crop the most confident face from a frame using a YOLO face model.
    """
    results = model(frame, device='cuda')[0]  # Get the first (and only) result
    if results.boxes is None or len(results.boxes) == 0:
        return None

    boxes = results.boxes
    scores = boxes.conf.cpu().numpy()
    coords = boxes.xyxy.cpu().numpy()

    best_idx = scores.argmax()
    x1, y1, x2, y2 = map(int, coords[best_idx])

    if scores[best_idx] < min_conf:
        return None

    return frame[y1:y2, x1:x2]

def pick_best_frame_if(frames, min_det_score=0.6, max_yaw_threshold=45.0):
    """
    Picks the best face frame from a list using InsightFace
    """
    best_face_frame = None
    best_score = -1

    for frame, score, _ in frames:
        faces = face_analyzer.get(frame[..., ::-1])  # BGR expected
        if not faces:
            continue

        for face in faces:
            det_score = face['det_score']
            yaw = abs(face['pose'][0])
            if det_score >= min_det_score and yaw <= max_yaw_threshold:
                if det_score > best_score:
                    best_face_frame = frame
                    best_score = det_score

    if best_face_frame is not None:
        return best_face_frame, best_score
    else:
        # fallback to sharpest frame
        # sharpest_frame, sharpest_score, _ = sorted(frames, key=lambda x: x[1], reverse=True)[0]
        # return none since it cannot be of any use if insightface cannot detect a face
        return None, None


def match_speakers_to_tracks(video_path, diarization, speakers_in_video_dict):
    clip = VideoFileClip(video_path)
    max_duration = clip.duration
    print(f"Video is {max_duration}s long")
    fps = int(clip.fps)
    print(f"fps: {fps}")
    speakers_in_video = []
    for person_idx, (frame, score) in speakers_in_video_dict.items():
        print(person_idx)
        speakers_in_video.append(frame)

    known_encodings_ins = []
    for img in speakers_in_video:
        faces = face_analyzer.get(img[..., ::-1])
        if faces:
            encoding = faces[0].embedding
            known_encodings_ins.append(encoding)
            print("Test successful with insightface")
        else:
            print("Warning: No face encoding found for a speaker image, skipping.")
    matched_results = []

    for turn, _, speaker_id in diarization.itertracks(yield_label=True):
        start, end = turn.start, np.clip(turn.end, 0, max_duration)
        print(f"\nProcessing speaker {speaker_id} turn from {start:.2f}s to {end:.2f}s")
        subclip = VideoFileClip(video_path).subclipped(start_time=start, end_time=end)
        # save subclip
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video_file:
            subclip.write_videofile(temp_video_file.name)
            sub_video_path = temp_video_file.name
        track_history = track_persons_in_video(sub_video_path)


        os.remove(sub_video_path)


        speaker_audio = clip.audio.subclipped(start, end)
        temp_audio_path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        speaker_audio.write_audiofile(temp_audio_path, logger=None)

        # audio_array, sr = librosa.load(video_path, sr=16000, offset=start, duration=end-start)
        audio_array, sr = librosa.load(temp_audio_path, sr=16000)

        if not is_speech_dominant(audio_array):
            print(f"[PANNs] Segment from {start:.2f}s to {end:.2f}s is likely music/singing. Skipping.")
            continue

        best_score = 0.0 # -float("inf")
        best_track = None

        pseudo_idx = 0
        cr_prev = None
        
        for track_idx, face_tracks in track_history.items():   
            frames = [frame for (frame, _, _) in face_tracks]
            # plt.imshow(frames[0])
            # plt.show()
            start = time.perf_counter()
            cropped_frames, num_valid_frames = crop_faces_yolo_batched(frames, YOLO("yolov12s-face.pt", verbose=False))
            end = time.perf_counter()
            print(f"Face cropping took {end - start:.2f}s for {len(frames)} frames")
            # cropped_frames = []
            # for f in frames:
            #     cr = crop_face_from_frame(f)
            #     #cr = crop_face_from_frame_yolo(f, model= YOLO("yolov12n-face.pt", verbose=False))
            #     if cr is not None:
            #         cropped_frames.append(cr)
            #         cr_prev = cr
            #     else:
            #         print("No face detected in frame, using previous crop if available.")
            #         if cr_prev is not None:
            #             cropped_frames.append(cr_prev)
            
            # score = compute_lipsync_score_syncnet(cropped_frames, audio_array, sr)

            # print(f"Frames: {len(cropped_frames)}, Audio length: {len(audio_array)/16000:.2f}s")
            # plt.figure(figsize=(12, 2))
            # plt.plot(audio_array)
            # plt.title("Audio waveform for lipsync scoring")
            # plt.show()

            if not cropped_frames or any(f is None or num_valid_frames < 10 for f in cropped_frames):
                print("Warning: Skipping lipsync score due to empty or invalid cropped frames. At least 10 frames are required.")
                score = 0.0
            else:
                print(f"Computing lipsync score for track {track_idx} with {num_valid_frames} valid frames")
                score = compute_lipsync_score_syncnet(cropped_frames, audio_array, sr)
            
            print(f"Track {track_idx}: Sync score = {score:.4f}")
            print(f"Pseudo index was {pseudo_idx}")
            # plt.imshow(frames[0])
            # plt.show()
            if score > best_score:
                best_score = score
                best_track = pseudo_idx # track_idx
            pseudo_idx += 1
        print(f"Best track index: {best_track} with score {best_score:.4f}")
        if best_track is not None:
            i = 0
            # for track_id, crops_scores in track_history.items():
            for track_id, face_tracks in track_history.items():
                # if track_id == track_idx:

                if i == best_track:
                    # Find the frame with the highest score
                    sorted_tracks = sorted(face_tracks, key=lambda x: x[1], reverse=True)
                    # scores = [score for (_, score) in face_tracks]
                    # frames = [frame for (frame, _) in face_tracks]

                    best_crop = None
                    best_score = None
                    # for frame, score, _ in sorted_tracks:
                    #     encodings = face_recognition.face_encodings(frame)
                    #     if encodings:
                    #         best_crop = frame
                    #         best_score = score
                    #         break
                    best_crop, best_score = pick_best_frame_if(sorted_tracks, min_det_score=0.6, max_yaw_threshold=45.0)
                    # if best_crop is None
                    if best_crop is None:
                        # Fallback to highest score
                        print("No face detected in best crop - skipping this track.")
                        best_crop, best_score, _ = sorted_tracks[0]
                    
                   

                    best_track_id = track_id
                    
                    # best_idx = int(np.argmax(scores))
                    # best_crop = frames[best_idx]
                    # best_track_id = track_id
                    print("Best crop found for track id:", best_track_id)
                    # plt.imshow(best_crop)
                    # plt.show()
                i += 1
        

            # now compare the best crop to the already identified speakers
            if best_track_id is not None:
                # encoding = face_encodings_per_person[best_person]
                print(f"Best person has temporary track id: {best_track_id}")

                faces = face_analyzer.get(best_crop[..., ::-1])
                if not faces:
                    print("Warning: No face detected in the best crop, skipping this track.")
                    continue
                query_embedding = faces[0].embedding
                cos_sim = cosine_similarity([query_embedding], known_encodings_ins)[0]
                matched_id = int(np.argmax(cos_sim))
                print(cos_sim)
                print(f"matched id acc. to cosine: {matched_id}")
                # if True in matches:
                if np.max(cos_sim) < 0.2:  # threshold for cosine similarity
                    print("Warning: Low cosine similarity — match may be unreliable.")
                # matched_id = matches.index(True)
                # print(f"Found a match to {matched_id} ")
                # plt.imshow(speakers_in_video[matched_id])
                # plt.show()
                # matched_triples.append((speakers_in_video[matched_id], wav_path, speaker_id))
                person_id = 0
                for person_idx, (frame, score) in speakers_in_video_dict.items():
                    if person_id == matched_id:
                        person_id = person_idx
                        break
                    else:
                        person_id += 1
                # FIXME: is this necessary????
                wav_path = "data/audios/" + f"speaker_{speaker_id}.wav"
                # matched_results.append({'speaker_frame': speakers_in_video[matched_id], 'wav_path': wav_path, 'speaker_id': speaker_id,
                                    # 'matched_id': matched_id})
                print(f"Found match to {person_id}")
                matched_results.append({'speaker_frame': speakers_in_video[matched_id], 'wav_path': wav_path, 'speaker_id': speaker_id,
                                    'matched_id': matched_id, 'person_id': person_id})


        else:
            print(f"No good match found for speaker {speaker_id}")

    return matched_results

#parser method, atm adjusted for face model
def parse_age(result):
    try:
        if result is None:
            return None
        if isinstance(result.get("age"), dict):
            return float(result["age"].get("raw", None))
        return float(result["age"])
    except Exception:
        return None

#parser method, atm adjusted for face model
def parse_gender(result):
    try:
        g = result.get("gender") if result else None
        if not isinstance(g, dict):
            return None

        # Already correct
        if "male" in g and "female" in g and set(g) <= {"male", "female"}:
            return {"male": float(g["male"]), "female": float(g["female"])}

        # Voice model format (includes "child" or other labels)
        if "male" in g and "female" in g:
            male, female = float(g["male"]), float(g["female"])
            total = male + female
            return {"male": male / total, "female": female / total} if total > 0 else {"male": 0.5, "female": 0.5}

        # Classification format: gender + confidence
        if "gender" in g and "confidence" in g:
            conf = float(g["confidence"])
            return {"male": conf, "female": 1 - conf} if g["gender"] == "male" else {"female": conf, "male": 1 - conf}

        return None
    except Exception:
        return None
    
def log_error_to_file(status_code, detail):
    timestamp = datetime.now().isoformat()
    with open("ensemble_error.log", "a") as log:
        log.write(f"[{timestamp}] ❌ XGBoost API returned {status_code}\n")
        log.write(f"{json.dumps(detail, indent=2)}\n\n")

def callXGB(voice_result, face_result, gait_result):
    # Extract age predictions (use None or dummy if unavailable)
        voice_age = parse_age(voice_result)
        face_age  = parse_age(face_result)
        gait_age  = gait_result["final_age"]
        # gait_age = gait_result["final_age"] if gait_result else None

        voice_gender = parse_gender(voice_result)
        face_gender  = parse_gender(face_result)
        gait_gender  = None

        # print("!!gait_age: ", gait_age)
        # logger.info(f"Ensemble input ages: voice={voice_age}, face={face_age}, gait={gait_age}")
        # Prepare request to XGBoost ensemble container
        ensemble_payload = {
            "ages": [voice_age, face_age, gait_age],
            "genders": [voice_gender, face_gender, gait_gender]
        }
        # logger.info(f"Ensemble payload: {json.dumps(ensemble_payload, indent=2)}")
        # logger.info(f"Raw ensemble response: {ensemble_response.text}")
        #print("Sending to ensemble:", json.dumps(ensemble_payload, indent=2))
        try:
            ensemble_response = requests.post(
                "http://xgb:8007/ensemble-predict",
                json=ensemble_payload
            )
            if ensemble_response.status_code != 200:
                try:
                    error_detail = ensemble_response.json()
                except ValueError:
                    error_detail = {"raw": ensemble_response.text}  # fallback
                log_error_to_file(ensemble_response.status_code, error_detail)
            result = ensemble_response.json()
            print("Final ensemble prediction:", json.dumps(result, indent=2))
            return result
        except Exception as e:
            print(f"Failed to get ensemble prediction: {e}")
            return None
        

def save_predictions(job_id, person_id, video_src, face_result, voice_result, gait_result, ensemble_result):
    print(video_src)
    print("predictions are being saved")
    video_name = os.path.basename(video_src)           # → "my_video.mp4"
    #safe_name = os.path.splitext(video_name)[0] 

    #this line only for running in XGB training mode (through main method)
    base_path = Path(video_src).resolve()
    safe_name = base_path.parent.name if base_path.name == "" else base_path.stem

    results = {
        "job_id": job_id,
        "time": datetime.now().isoformat(),
        "person_id": person_id,
        "face": face_result,
        "voice": voice_result,
        "gait": gait_result,
        "ensemble": ensemble_result
    }

    output_path = f"data/temp/results_{safe_name}_PERSON_{person_id}.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)


def call_models(features, skip_gait=False):
    global face_analyzer, panns_model, sync_model, pipeline_dia
    for person in features:
        idx = person['ID']
        frame_path = person['frame_path']
        audio_path = person['audio_path']
        video_path = person['video_path']

        # ensure dict exists
        person.setdefault('modality_predictions', {})

        print(f"Processing person {idx}...")
        voice_result = face_result = gait_results = None
        # VOICE
        if audio_path:
            try:
                with open(audio_path, 'rb') as f:
                    response = requests.post("http://voice-age:8001/predict", files={'file': f})
                voice_result = response.json()
                print("Voice model response:", json.dumps(voice_result, indent=2))
                person['modality_predictions']['voice'] = float(voice_result.get("age", 0))
            except Exception as e:
                print(f"[Voice] Error: {e}")

        # FACE
        if frame_path:
            try:
                with open(frame_path, 'rb') as f:
                    response = requests.post("http://face-age:8000/predict", files={'file': f})
                face_result = response.json()
                print("Face model response:", json.dumps(face_result, indent=2))
                person['modality_predictions']['face'] = float(face_result.get("age", 0))
            except Exception as e:
                print(f"[Face] Error: {e}")

        # GAIT
        print("Clearing GPU cache before gait...")
        try:
            # del face_analyzer
            # del panns_model
            # del sync_model
            # if "pipeline_dia" in globals():
            #     del pipeline_dia
            # gc.collect()
            torch.cuda.empty_cache()
            gc.collect()
        except Exception as e:
            print(f"[Cleanup warning] {e}")
        
        if not skip_gait and video_path:
            try:
                # Get patient folder and .mp4 filename
                patient_folder = os.path.dirname(video_path)
                video_filename = os.path.basename(video_path)
                folder_name = os.path.basename(patient_folder)
                zip_path = os.path.join(os.path.dirname(patient_folder), f"{folder_name}.zip")

                # Zip only the .mp4, preserving folder structure
                with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                    arcname = os.path.join(folder_name, video_filename)  # e.g., patient001/walk.mp4
                    zipf.write(video_path, arcname=arcname)

                with open(zip_path, 'rb') as f:
                    response = requests.post("http://gait-age:8005/predict", files={'folder': f})
                results_zip_path = os.path.join(os.path.dirname(zip_path), "gait_results.zip")
                with open(results_zip_path, "wb") as out:
                    out.write(response.content)

                gait_results = handle_gait_results(results_zip_path, idx)
                person["gait_age"] = gait_results["final_age"]

                # NEW: copy per-modality gait predictions into person['modality_predictions']
                # keys like: gait_silhouette, gait_gmflow, gait_densepose, gait_alphapose
                if "modality_predictions" in gait_results:
                    person["modality_predictions"].update(gait_results["modality_predictions"])

                
                person["sample_images"] = gait_results["sample_images"]

            except Exception as e:
                print(f"[Gait] Error: {e}")
        else:
            gait_results = {
                        "modality_predictions": {},  # will hold gait_silhouette/gmflow/densepose/alphapose
                        "final_age": None,
                        "sample_images": []
                    }
            person["gait_age"] = gait_results["final_age"]

            # NEW: copy per-modality gait predictions into person['modality_predictions']
            # keys like: gait_silhouette, gait_gmflow, gait_densepose, gait_alphapose
            if "modality_predictions" in gait_results:
                person["modality_predictions"].update(gait_results["modality_predictions"])

            
            person["sample_images"] = gait_results["sample_images"]
            
        ensemble_result = callXGB(voice_result, face_result, gait_results)
        person["voice_age"] = voice_result
        person["face_age"] = face_result
        person["ensemble_result"] = ensemble_result
        
        #return only relative path to person preview to frontend
        raw_frame_path = person.get('frame_path')
        if raw_frame_path and os.path.exists(raw_frame_path):
            rel_path = os.path.relpath(raw_frame_path, "data/temp")
            web_path = f"/static/{rel_path.replace(os.sep, '/')}"
            person['frame_path'] = web_path

        
    return features


def log_debug(message, zip_path):
    log_file = os.path.join(os.path.dirname(zip_path), "gait_debug.log")
    with open(log_file, "a") as f:
        f.write(str(message) + "\n")


def handle_gait_results(zip_path, person_id):
    if not zip_path or not os.path.exists(zip_path):
        raise FileNotFoundError(f"Invalid ZIP path: {zip_path}")

    zip_stem = os.path.splitext(os.path.basename(zip_path))[0].replace("gait_results_", "")
    extract_dir = os.path.join(os.path.dirname(zip_path), zip_stem, str(person_id))
    if os.path.exists(extract_dir):
        shutil.rmtree(extract_dir)
    os.makedirs(extract_dir, exist_ok=True)

    results = {
        "modality_predictions": {},  # will hold gait_silhouette/gmflow/densepose/alphapose
        "final_age": None,
        "sample_images": []
    }

    log_debug(f"[Gait Model] Extracting ZIP for person {person_id}", zip_path)

    # Extract ZIP into extract_dir
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)

    # ---------- 1) Final fused prediction ----------
    fused_csv = os.path.join(extract_dir, "boosted_predictions.csv")
    if os.path.exists(fused_csv):
        try:
            df = pd.read_csv(fused_csv)
            if not df.empty:
                # if file has multiple rows, prefer the one that matches this person_id
                row = None
                if "ID" in df.columns:
                    m = df["ID"].astype(str) == str(person_id)
                    if m.any():
                        row = df[m].iloc[0]
                if row is None:
                    row = df.iloc[0]

                results["final_age"] = float(row["Predicted_Age"])
                results["modality_predictions"]["gait_fused"] = float(row["Predicted_Age"])
                log_debug(f"[Gait Model] Age prediction found: {results['final_age']}", zip_path)
            else:
                log_debug(f"[Gait Model] CSV empty for person {person_id}", zip_path)
        except Exception as e:
            log_debug(f"[Gait Model] Failed reading fused CSV: {e}", zip_path)
    else:
        log_debug(f"[Gait Model] CSV missing for person {person_id}", zip_path)

    # ---------- 2) Per-modality breakdown ----------
    breakdown_csv = os.path.join(extract_dir, "per_modality_predictions.csv")
    if os.path.exists(breakdown_csv):
        try:
            bdf = pd.read_csv(breakdown_csv)
            if not bdf.empty:
                # find matching row
                brow = None
                if "ID" in bdf.columns:
                    m = bdf["ID"].astype(str) == str(person_id)
                    if m.any():
                        brow = bdf[m].iloc[0]
                if brow is None:
                    brow = bdf.iloc[0]

                # Map fusion column names → friendly keys
                # These column names come from inference_boosted’s fusion bundle
                col_map = {
                    "pred_silhouette": "gait_silhouette",
                    "pred_gmflow": "gait_gmflow",                      # optical flow path
                    "pred_densepose": "gait_densepose",
                    "pred_alphapose": "gait_alphapose"
                }
                for src, dst in col_map.items():
                    if src in bdf.columns and not pd.isna(brow.get(src)):
                        try:
                            results["modality_predictions"][dst] = float(brow[src])
                        except Exception:
                            pass
        except Exception as e:
            log_debug(f"[Gait Model] Failed reading breakdown CSV: {e}", zip_path)
    else:
        log_debug(f"[Gait Model] Breakdown CSV missing", zip_path)

    # ---------- 3) Sample images from each modality (incl. alphapose) ----------
    images_root = os.path.join(extract_dir, "images")
    if os.path.exists(images_root):
        for modality_dir in os.listdir(images_root):
            modality_path = os.path.join(images_root, modality_dir)
            log_debug(f"[Gait Model] Checking {modality_path}", zip_path)
            if not os.path.isdir(modality_path):
                continue

            # Find the patient-specific subfolder (e.g. .../alphapose/patient_001)
            subdirs = [d for d in os.listdir(modality_path) if os.path.isdir(os.path.join(modality_path, d))]
            if not subdirs:
                continue
            # pick first subdir (we send a single patient per request)
            person_dir = os.path.join(modality_path, subdirs[0])

            # png + jpg (alphapose vis are usually jpg)
            images = sorted(
                glob(os.path.join(person_dir, "*.png")) +
                glob(os.path.join(person_dir, "*.jpg")) +
                glob(os.path.join(person_dir, "*.jpeg"))
            )
            log_debug(f"[Gait Model] Found {len(images)} images in {person_dir}", zip_path)

            n = len(images)
            if n == 0:
                continue
            # choose up to 3 nicely spaced images
            if n <= 3:
                selected = images
            else:
                idxs = [int(n * r) for r in [0.25, 0.5, 0.75]]
                idxs = [min(i, n - 1) for i in idxs]
                selected = [images[i] for i in idxs]

            for img_path in selected:
                rel_path = os.path.relpath(img_path, "data/temp")
                web_path = f"/static/{rel_path.replace(os.sep, '/')}"
                results["sample_images"].append(web_path)
    else:
        log_debug(f"[Gait Model] No images folder found in {extract_dir}", zip_path)

    log_debug(f"[Gait Model] Final gait age: {results['final_age']}", zip_path)
    return results



def extract_video_features(video_path, output_dir):
    """
    Extracts features from a single .mp4 file, saves all outputs to output_dir, and returns the features list.
    """
    

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    audio_output_path = os.path.join(output_dir, 'output.wav')
    fixed_fps_video_path = os.path.join(output_dir, 'fixed_fps_video.mp4')

    # extract audio with correct sample rate
    try:
        subprocess.run([
            'ffmpeg', '-y',
            '-i', video_path,
            '-ac', '1',
            '-ar', '16000',
            audio_output_path
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"FFmpeg failed for {video_path}: {e}. Skipping this file.")
        return []

    # convert video to fixed 25 fps
    try:
        subprocess.run([
            'ffmpeg', '-y',
            '-i', video_path,
            '-r', '25',
            '-vf', 'fps=25',
            fixed_fps_video_path
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"FFmpeg (fps conversion) failed for {video_path}: {e}. Skipping this file.")
        return []

    video_path_fixed = fixed_fps_video_path

    print("Track all Persons in the Video!")
    track_history = track_persons_in_video(video_path=video_path_fixed)
    # save person videos
    
    for track_id, frames in track_history.items():
        if len(frames) < 10:
            print(f"Skipping track {track_id} (only {len(frames)} frames)")
            continue
        new_folder = os.path.join(output_dir, f'PERSON_{track_id}')
        if not os.path.exists(new_folder):
            os.makedirs(new_folder)

        height, width, _ = frames[0][2].shape
        out = cv2.VideoWriter(f"{new_folder}/person_{track_id}.mp4", cv2.VideoWriter_fourcc(*'mp4v'), 25, (width, height))
        for _, _, masked_frame in frames:
            out.write(cv2.cvtColor(masked_frame, cv2.COLOR_RGB2BGR))
        out.release()

    print("Saved Videos")
    # best_frames = pick_best_frames(track_history)
    best_frames = pick_best_frames_if(track_history)
    frames = [v[0] for v in best_frames.values()]
    # filtered_frames, filtered_frames_dict = remove_non_faces(best_frames)
    # filtered_frames, filtered_frames_dict = remove_non_faces_yolo(best_frames)
    filtered_frames, filtered_frames_dict = remove_non_faces_if(best_frames)
    # plot_images(filtered_frames)

    # extract audio for diarization
    clip = VideoFileClip(video_path_fixed)
    audio_path = audio_output_path
    clip.audio.write_audiofile(audio_path)

    # use global pipeline_dia if available, else create
    global pipeline_dia
    if 'pipeline_dia' not in globals():
        if torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')
        pipeline_dia = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1").to(device)


    diarization = pipeline_dia(audio_path)
    
    grouped_diarization = group_speaker_turns(diarization, max_gap=1.5)

    filtered_dia = filter_diarization(grouped_diarization, min_length=2)
    # save_speakers(audio_path=audio_path, diarization=filtered_dia, output_path=os.path.join(output_dir, ''))
    save_speakers(audio_path=audio_path, diarization=filtered_dia, output_path=os.path.join(output_dir, ''))

    matched_results = match_speakers_to_tracks(video_path_fixed, filtered_dia, filtered_frames_dict)
    print(matched_results)

    features = []
    added_person_ids = set()

    # === 1. Add persons with face + audio ===
    for result in matched_results:
        person_id = result['person_id']
        print(f"Processing person {person_id} with speaker {result['speaker_id']}")
        # plt.imshow(result['speaker_frame'])
        # plt.show()
        if person_id in added_person_ids:
            continue
        new_folder = os.path.join(output_dir, f'PERSON_{person_id}')
        if not os.path.exists(new_folder):
            os.makedirs(new_folder)
        frame_path = os.path.join(new_folder, 'image.png')
        audio_path = os.path.join(new_folder, f"{result['speaker_id']}.wav")
        video_path = os.path.join(new_folder, f'person_{person_id}.mp4')
        if not os.path.exists(video_path):
            video_path = None
        filtered_frame = mask_background_faces_yolo(result['speaker_frame'], YOLO("yolov12n-face.pt", verbose=False), min_conf=0.3, mode='black')
        cv2.imwrite(filename=frame_path, img=cv2.cvtColor(filtered_frame, cv2.COLOR_BGR2RGB))
        # cv2.imwrite(filename=frame_path, img=cv2.cvtColor(result['speaker_frame'], cv2.COLOR_BGR2RGB))
        shutil.copyfile(
            src=os.path.join(output_dir, result['wav_path'].split("/")[-1]),
            dst=audio_path
        )

        features.append({
            'ID': person_id,
            'frame_path': frame_path,
            'audio_path': audio_path,
            'video_path': video_path,
        })
        added_person_ids.add(person_id)
    


    # === 2. Add persons with face only ===
    for person_id, (frame, _) in filtered_frames_dict.items():
        if person_id in added_person_ids:
            continue
        new_folder = os.path.join(output_dir, f'PERSON_{person_id}')
        frame_path = os.path.join(new_folder, 'image.png')
        video_path = os.path.join(new_folder, f'person_{person_id}.mp4')
        if not os.path.exists(new_folder):
            os.makedirs(new_folder)
        if not os.path.exists(video_path):
            video_path = None
        filtered_frame = mask_background_faces_yolo(frame, YOLO("yolov12n-face.pt", verbose=False), min_conf=0.3, mode='black')
        cv2.imwrite(filename=frame_path, img=cv2.cvtColor(filtered_frame, cv2.COLOR_BGR2RGB))
        # cv2.imwrite(filename=frame_path, img=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        features.append({
            'ID': person_id,
            'frame_path': frame_path,
            'audio_path': None,
            'video_path': video_path,
        })
        added_person_ids.add(person_id)

    # === 3. Add persons with only gait (no face, no audio) ===
    for person_id in track_history.keys():
        if person_id in added_person_ids:
            continue
        new_folder = os.path.join(output_dir, f'PERSON_{person_id}')
        video_path = os.path.join(new_folder, f'person_{person_id}.mp4')
        if not os.path.exists(video_path):
            continue
            #video_path = None
        features.append({
            'ID': person_id,
            'frame_path': None,
            'audio_path': None,
            'video_path': video_path,
        })
        added_person_ids.add(person_id)

    # === Save features.json ===
    features_json_path = os.path.join(output_dir, 'features.json')
    with open(features_json_path, 'w') as f:
        json.dump(features, f, indent=2)

    print(f"Features for video {video_path} written to {features_json_path}")

    return features

if __name__ == "__main__":

    # features = extract_video_features(
        # video_path="data/videos/gvf_KTV02.mp4", output_dir="data/temp/matches_2/")    
    features = extract_video_features(
        video_path="data/videos/test_video_9.mp4", output_dir="data/temp/matches_15/")
        # video_path="data/videos/walk_and_talk.mp4", output_dir="data/temp/matches_13/")
    # features = extract_video_features(
    #     video_path="data/videos/test_video_14.mp4", output_dir="data/temp/matches_10/")
    print("Extracted features:")
    print(json.dumps(features, indent=2))
    print("Calling models for each person...")
    # call_models(features)

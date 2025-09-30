import base64
from flask import Flask, request, jsonify, send_file
import os
import uuid
import tempfile
from flask_cors import CORS
from feature_extraction import extract_video_features, call_models

app = Flask(__name__, static_url_path=None)  # Disable default static routing
CORS(app, resources={r"/*": {"origins": "*"}})

@app.route('/static/<path:filename>')
def serve_file(filename):
    base_dir = os.path.join(app.root_path, "data", "temp")
    file_path = os.path.join(base_dir, filename)

    print(f"[DEBUG] Full file path: {file_path}")
    if not os.path.isfile(file_path):
        return "File not found", 404
    return send_file(file_path)

@app.route('/process', methods=['POST'])
def process_video():
    if 'video' not in request.files:
        return jsonify({"error": "No video file uploaded"}), 400

    video_file = request.files['video']
    if video_file.filename == '':
        return jsonify({"error": "Empty filename"}), 400

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            video_path = tmp.name
            video_file.save(video_path)

        output_dir = f"data/temp/matches_{uuid.uuid4().hex[:6]}"
        os.makedirs(output_dir, exist_ok=True)

        skip_gait = request.form.get("skip_gait", "0") == "1"
        # print(f"[DEBUG] skip_gait value: {skip_gait}")
        features = extract_video_features(video_path, output_dir)
        features = call_models(features, skip_gait=skip_gait)
        # print(f"[DEBUG] Features extracted: {features}")
        return jsonify({"results": features})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(video_path):
            os.remove(video_path)
            
            
@app.route("/getimage", methods=["GET"])
def get_image():
    path = request.args.get("path")  
    if not path:
        return jsonify({"success": 0, "error": "No path provided"})

    full_path = os.path.join(app.root_path, "data", "temp", path)
    if not os.path.isfile(full_path):
        return jsonify({"success": 0, "error": "File not found"})

    with open(full_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return jsonify({"success": 1, "image": encoded})

@app.route('/health')
def health():
    return jsonify({"status": "ok"})
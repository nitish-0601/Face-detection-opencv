"""
FaceVision AI — Flask REST API Server
Connects Python + OpenCV + NumPy recognition pipeline to the live Web Dashboard.
Run: python app.py
"""

import base64
from dataclasses import asdict
from flask import Flask, jsonify, request
from flask_cors import CORS
import cv2
import numpy as np

from face_engine import RecognitionPipeline

app = Flask(__name__)
CORS(app)

pipeline = RecognitionPipeline()


def decode_base64_image(data_url: str) -> np.ndarray:
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(encoded)
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Invalid image payload.")
    return frame


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online",
        "engine": "Python OpenCV + NumPy OOP Pipeline",
        "enrolled_faces": len(pipeline.recognizer.registry),
        "names": list(pipeline.recognizer.registry.keys()),
    })


@app.route("/api/detect", methods=["POST"])
def detect():
    payload = request.get_json(silent=True) or {}
    if "image" not in payload:
        return jsonify({"success": False, "error": "Missing base64 image field"}), 400
    try:
        frame = decode_base64_image(payload["image"])
        results = pipeline.process_frame(frame)
        return jsonify({
            "success": True,
            "count": len(results),
            "detections": [asdict(r) for r in results],
        })
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/api/enroll", methods=["POST"])
def enroll():
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    if not name or "image" not in payload:
        return jsonify({"success": False, "error": "Provide both name and image"}), 400
    try:
        frame = decode_base64_image(payload["image"])
        norm_gray, _ = pipeline.preprocessor.to_normalized_gray(frame)
        boxes = pipeline.detector.detect(norm_gray)
        if not boxes:
            return jsonify({"success": False, "error": "No face detected in frame"}), 400
        roi = pipeline.preprocessor.extract_roi(norm_gray, boxes[0])
        info = pipeline.recognizer.enroll(name, roi)
        return jsonify({"success": True, "enrolled": info})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/api/logs", methods=["GET"])
def logs():
    return jsonify({"success": True, "logs": pipeline.logger.recent})


if __name__ == "__main__":
    print("FaceVision AI Python/OpenCV API running on http://127.0.0.1:5001")
    app.run(host="127.0.0.1", port=5001, debug=False)

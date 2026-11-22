"""
FaceVision AI — Modular Real-Time Face Detection & Recognition Engine
Tech Stack: Python, OpenCV, NumPy, Object-Oriented Programming (OOP)
Author: Nitish Sharma (github.com/nitish-0601)
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class DetectionResult:
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    name: str
    confidence: float
    lighting_score: float
    latency_ms: float
    timestamp: str


class FramePreprocessor:
    """Handles grayscale conversion, CLAHE lighting normalization, and ROI standardization."""

    def __init__(self, target_size: Tuple[int, int] = (128, 128)) -> None:
        self.target_size = target_size
        self.clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))

    def to_normalized_gray(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lighting_score = float(np.mean(gray) / 255.0)
        denoised = cv2.GaussianBlur(gray, (3, 3), 0)
        normalized = self.clahe.apply(denoised)
        return normalized, round(lighting_score * 100.0, 1)

    def extract_roi(self, gray: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = bbox
        roi = gray[max(0, y): y + h, max(0, x): x + w]
        resized = cv2.resize(roi, self.target_size, interpolation=cv2.INTER_AREA)
        return cv2.equalizeHist(resized)


class FaceDetector:
    """Haar Cascade multi-scale face detector with frame quality validation."""

    def __init__(self, scale_factor: float = 1.15, min_neighbors: int = 5, min_size: Tuple[int, int] = (48, 48)) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.classifier = cv2.CascadeClassifier(cascade_path)
        if self.classifier.empty():
            raise RuntimeError(f"Failed to load Haar Cascade from {cascade_path}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, gray_frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        faces = self.classifier.detectMultiScale(
            gray_frame,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


class FaceRecognizer:
    """
    Lightweight, zero-contrib NumPy spatial + gradient descriptor recognizer.
    Computes L2-normalized multi-block spatial luminance & Sobel gradient embeddings
    and matches identities via cosine similarity.
    """

    def __init__(self, threshold: float = 0.78, store_path: str = "enrolled_faces.json") -> None:
        self.threshold = threshold
        self.store_path = Path(store_path)
        self.registry: Dict[str, List[float]] = {}
        self._load_registry()

    def _load_registry(self) -> None:
        if self.store_path.exists():
            try:
                self.registry = json.loads(self.store_path.read_text(encoding="utf-8"))
            except Exception:
                self.registry = {}

    def _save_registry(self) -> None:
        self.store_path.write_text(json.dumps(self.registry, indent=2), encoding="utf-8")

    @staticmethod
    def compute_embedding(roi_128: np.ndarray) -> np.ndarray:
        # 1) 8x8 downsampled spatial intensity descriptor (64 dims)
        grid = cv2.resize(roi_128, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
        # 2) Sobel gradient magnitude descriptor on 8x8 grid (64 dims)
        gx = cv2.Sobel(roi_128, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi_128, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        grad_grid = cv2.resize(mag, (8, 8), interpolation=cv2.INTER_AREA).flatten()

        vec = np.concatenate([grid, grad_grid])
        norm = float(np.linalg.norm(vec)) + 1e-8
        return vec / norm

    def enroll(self, name: str, roi_128: np.ndarray) -> Dict[str, object]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Name cannot be empty.")
        emb = self.compute_embedding(roi_128)
        self.registry[clean_name] = [round(float(v), 6) for v in emb]
        self._save_registry()
        return {"name": clean_name, "dims": int(emb.shape[0]), "total_enrolled": len(self.registry)}

    def recognize(self, roi_128: np.ndarray) -> Tuple[str, float]:
        if not self.registry:
            return "Unknown", 0.0

        query = self.compute_embedding(roi_128)
        best_name = "Unknown"
        best_sim = 0.0

        for name, saved_vec in self.registry.items():
            ref = np.asarray(saved_vec, dtype=np.float32)
            sim = float(np.dot(query, ref))
            if sim > best_sim:
                best_sim = sim
                best_name = name

        if best_sim >= self.threshold:
            return best_name, round(best_sim * 100.0, 1)
        return "Unknown", round(best_sim * 100.0, 1)


class RecognitionLogger:
    """Automated CSV logger with per-identity cooldown deduplication."""

    def __init__(self, csv_path: str = "recognition_logs.csv", cooldown_sec: float = 5.0) -> None:
        self.csv_path = Path(csv_path)
        self.cooldown_sec = cooldown_sec
        self._last_seen: Dict[str, float] = {}
        self.recent: List[Dict[str, object]] = []

        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "name", "confidence_pct", "lighting_pct", "latency_ms"])

    def log(self, result: DetectionResult) -> None:
        now = time.time()
        last = self._last_seen.get(result.name, 0.0)
        if now - last < self.cooldown_sec:
            return
        self._last_seen[result.name] = now

        row = asdict(result)
        self.recent.insert(0, row)
        self.recent = self.recent[:100]

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([result.timestamp, result.name, result.confidence, result.lighting_score, result.latency_ms])


class RecognitionPipeline:
    """Orchestrates preprocessing, detection, recognition, logging, and live webcam stream."""

    def __init__(self) -> None:
        self.preprocessor = FramePreprocessor()
        self.detector = FaceDetector()
        self.recognizer = FaceRecognizer()
        self.logger = RecognitionLogger()

    def process_frame(self, frame: np.ndarray) -> List[DetectionResult]:
        t0 = time.perf_counter()
        norm_gray, lighting_score = self.preprocessor.to_normalized_gray(frame)
        boxes = self.detector.detect(norm_gray)
        results: List[DetectionResult] = []

        for bbox in boxes:
            roi = self.preprocessor.extract_roi(norm_gray, bbox)
            name, conf = self.recognizer.recognize(roi)
            latency = round((time.perf_counter() - t0) * 1000.0, 2)
            det = DetectionResult(
                bbox=bbox,
                name=name,
                confidence=conf,
                lighting_score=lighting_score,
                latency_ms=latency,
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )
            results.append(det)
            self.logger.log(det)

        return results

    def run_webcam(self, camera_index: int = 0) -> None:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError("Could not access webcam. Ensure camera permissions are enabled.")

        print("FaceVision AI Live — Press [E] to Enroll face, [Q] to Quit.")
        prev_time = time.time()

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue

                detections = self.process_frame(frame)
                fps = 1.0 / max(1e-5, time.time() - prev_time)
                prev_time = time.time()

                for det in detections:
                    x, y, w, h = det.bbox
                    color = (16, 185, 129) if det.name != "Unknown" else (245, 158, 11)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    label = f"{det.name} ({det.confidence}%)"
                    cv2.rectangle(frame, (x, max(0, y - 28)), (x + w, y), color, -1)
                    cv2.putText(frame, label, (x + 6, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

                cv2.putText(frame, f"FaceVision AI | {fps:.1f} FPS | Enrolled: {len(self.recognizer.registry)}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (99, 102, 241), 2)
                cv2.imshow("FaceVision AI - Real-Time Face Detection & Recognition", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("e") and detections:
                    name = input("Enter name for detected face: ").strip()
                    if name:
                        norm_gray, _ = self.preprocessor.to_normalized_gray(frame)
                        roi = self.preprocessor.extract_roi(norm_gray, detections[0].bbox)
                        info = self.recognizer.enroll(name, roi)
                        print(f"Enrolled {info['name']} ({info['dims']}-dim vector)")
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    pipeline = RecognitionPipeline()
    pipeline.run_webcam()

# FaceVision AI — Real-Time Face Detection & Recognition System

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?style=for-the-badge&logo=vercel)](https://facevision-ai-khaki.vercel.app)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org)
[![NumPy](https://img.shields.io/badge/NumPy-Embeddings-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)

**🌐 Live Interactive Web Demo:** [https://facevision-ai-khaki.vercel.app](https://facevision-ai-khaki.vercel.app)

FaceVision AI is a modular, real-time face detection and recognition platform built with **Python, OpenCV, NumPy, Flask, and Object-Oriented Programming (OOP)** alongside a live browser Computer Vision Telemetry dashboard deployed on Vercel.

---

## ✨ Key Features

- **🎥 Real-Time Detection & Recognition:** Detects and identifies faces from live webcam streams, uploaded portraits, or Interactive Demo Mode with low-latency bounding boxes and match confidence scores.
- **🔬 4-Stage Preprocessing Pipeline Inspector:** Live visualization of `Raw ROI → BT.601 Grayscale → CLAHE / Histogram Normalization → 128-Dim Spatial + Sobel L2 Feature Descriptor`.
- **💡 Lighting-Invariant Recognition:** Automated histogram equalization stabilizes recognition accuracy across low-light, balanced, and high-glare environments.
- **🗂️ Modular Python OOP Architecture (`python/face_engine.py`):**
  - `FramePreprocessor` — Grayscale conversion, Gaussian denoising, CLAHE lighting normalization & 128×128 ROI standardization.
  - `FaceDetector` — OpenCV Haar Cascade multi-scale face detector with quality validation.
  - `FaceRecognizer` — 128-dim spatial luminance + Sobel gradient NumPy embeddings with L2 normalization & cosine similarity matching.
  - `RecognitionLogger` — Automated cooldown-deduplicated CSV logging (`timestamp`, `name`, `confidence`, `lighting`, `latency`).
  - `RecognitionPipeline` — Live webcam orchestrator (`python python/face_engine.py`) + Flask REST API (`python python/app.py`).
- **📊 Automated Recognition Telemetry & CSV Export:** One-click CSV export of timestamped recognition events.

---

## 🚀 Quick Start (Python + OpenCV)

```bash
cd python
pip install -r requirements.txt

# Option A: Run standalone OpenCV real-time webcam app
python face_engine.py

# Option B: Run Flask REST API (connects to web dashboard)
python app.py
```

---

## 👨‍💻 Author

**Nitish Sharma** — B.Tech Computer Science & Engineering  
- GitHub: [github.com/nitish-0601](https://github.com/nitish-0601)
- LinkedIn: [linkedin.com/in/nitishsharma006](https://www.linkedin.com/in/nitishsharma006)

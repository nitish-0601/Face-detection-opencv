/**
 * FaceVision AI — Browser Computer Vision Engine (Modular OOP)
 * Mirrors python/face_engine.py:
 *   FramePreprocessor -> FaceDetector -> FaceRecognizer -> RecognitionLogger
 */

export class FramePreprocessor {
  constructor(roiSize = 128) {
    this.roiSize = roiSize;
    this.off = document.createElement('canvas');
    this.off.width = roiSize;
    this.off.height = roiSize;
    this.ctx = this.off.getContext('2d', { willReadFrequently: true });
  }

  extractAndNormalize(sourceCanvas, bbox, enableNormalization = true) {
    const s = this.roiSize;
    this.ctx.clearRect(0, 0, s, s);
    this.ctx.drawImage(sourceCanvas, bbox.x, bbox.y, bbox.w, bbox.h, 0, 0, s, s);
    const rawImage = this.ctx.getImageData(0, 0, s, s);
    const data = rawImage.data;

    const gray = new Uint8ClampedArray(s * s);
    let sumLuma = 0;
    for (let i = 0, p = 0; i < data.length; i += 4, p++) {
      // BT.601 luminance formula
      const y = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
      gray[p] = y;
      sumLuma += y;
    }

    const avgLuma = sumLuma / (s * s);
    const lightingStability = Math.max(45, Math.min(99.5, 100 - Math.abs(avgLuma - 128) * 0.35));

    let normalized = new Uint8ClampedArray(gray);
    if (enableNormalization) {
      normalized = this.equalizeHistogram(gray);
    }

    return { rawImage, gray, normalized, avgLuma, lightingStability };
  }

  equalizeHistogram(gray) {
    const hist = new Uint32Array(256);
    for (let i = 0; i < gray.length; i++) hist[gray[i]]++;

    const cdf = new Float32Array(256);
    let acc = 0;
    let cdfMin = -1;
    for (let i = 0; i < 256; i++) {
      acc += hist[i];
      cdf[i] = acc;
      if (cdfMin < 0 && acc > 0) cdfMin = acc;
    }

    const denom = Math.max(1, gray.length - cdfMin);
    const lut = new Uint8ClampedArray(256);
    for (let i = 0; i < 256; i++) {
      lut[i] = Math.round(((cdf[i] - cdfMin) / denom) * 255);
    }

    const out = new Uint8ClampedArray(gray.length);
    for (let i = 0; i < gray.length; i++) out[i] = lut[gray[i]];
    return out;
  }

  renderGrayToCanvas(grayArr, canvas) {
    if (!canvas) return;
    const s = this.roiSize;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(s, s);
    for (let p = 0, i = 0; p < grayArr.length; p++, i += 4) {
      const v = grayArr[p];
      img.data[i] = v;
      img.data[i + 1] = v;
      img.data[i + 2] = v;
      img.data[i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
}

export class FaceDetector {
  constructor() {
    this.nativeDetector = typeof window !== 'undefined' && 'FaceDetector' in window
      ? new window.FaceDetector({ fastMode: true, maxDetectedFaces: 4 })
      : null;
    this.scanCanvas = document.createElement('canvas');
    this.scanCanvas.width = 160;
    this.scanCanvas.height = 95;
    this.scanCtx = this.scanCanvas.getContext('2d', { willReadFrequently: true });
  }

  async detect(sourceCanvas) {
    // 1. Try native Chromium Shape Detection API if available
    if (this.nativeDetector) {
      try {
        const faces = await this.nativeDetector.detect(sourceCanvas);
        if (faces && faces.length > 0) {
          return faces.map((f) => ({
            x: Math.max(0, Math.round(f.boundingBox.x)),
            y: Math.max(0, Math.round(f.boundingBox.y)),
            w: Math.round(f.boundingBox.width),
            h: Math.round(f.boundingBox.height),
            method: 'Native FaceDetector API',
          }));
        }
      } catch {
        // Fallback to YCbCr Chroma + Symmetry detector below
      }
    }

    // 2. Authentic YCbCr Skin-Chroma + Centroid Bounding Box Detector
    const sw = this.scanCanvas.width;
    const sh = this.scanCanvas.height;
    this.scanCtx.drawImage(sourceCanvas, 0, 0, sw, sh);
    const data = this.scanCtx.getImageData(0, 0, sw, sh).data;

    let minX = sw, maxX = 0, minY = sh, maxY = 0;
    let sumX = 0, sumY = 0, count = 0;
    const mask = new Uint8Array(sw * sh);

    for (let y = 4; y < sh - 4; y++) {
      for (let x = 8; x < sw - 8; x++) {
        const idx = (y * sw + x) * 4;
        const r = data[idx], g = data[idx + 1], b = data[idx + 2];
        // YCbCr skin-tone chrominance bounds
        const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
        if (cb >= 77 && cb <= 127 && cr >= 133 && cr <= 174 && r > 60) {
          mask[y * sw + x] = 1;
          sumX += x;
          sumY += y;
          count++;
        }
      }
    }

    if (count < 45) return [];

    const cx = sumX / count;
    const cy = sumY / count;

    // Filter outliers far from dominant facial cluster centroid
    for (let y = 4; y < sh - 4; y++) {
      for (let x = 8; x < sw - 8; x++) {
        if (!mask[y * sw + x]) continue;
        if (Math.abs(x - cx) < 38 && Math.abs(y - cy) < 34) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    const bw = maxX - minX;
    const bh = maxY - minY;
    if (bw < 14 || bh < 14) return [];

    const scaleX = sourceCanvas.width / sw;
    const scaleY = sourceCanvas.height / sh;

    // Normalize aspect to clean square-portrait face ROI
    const size = Math.max(bw * scaleX, bh * scaleY) * 1.12;
    const centerX = ((minX + maxX) / 2) * scaleX;
    const centerY = ((minY + maxY) / 2) * scaleY;

    const x = Math.max(4, Math.round(centerX - size / 2));
    const y = Math.max(4, Math.round(centerY - size / 2));
    const w = Math.min(sourceCanvas.width - x - 4, Math.round(size));
    const h = Math.min(sourceCanvas.height - y - 4, Math.round(size * 1.06));

    return [{ x, y, w, h, method: 'YCbCr Chroma Cluster' }];
  }
}

export class FaceRecognizer {
  constructor(storageKey = 'facevision_registry_v1') {
    this.storageKey = storageKey;
    this.registry = this.load();
  }

  load() {
    try {
      const raw = localStorage.getItem(this.storageKey);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  }

  save() {
    localStorage.setItem(this.storageKey, JSON.stringify(this.registry));
  }

  /**
   * Computes a 128-dim L2-normalized embedding:
   *  - 64 dims: 8x8 downsampled normalized spatial intensity
   *  - 64 dims: 8x8 Sobel edge gradient magnitude
   */
  computeEmbedding(normGray, roiSize = 128) {
    const gridN = 8;
    const block = roiSize / gridN;
    const vec = new Float32Array(128);

    // 1. Spatial luminance means
    for (let gy = 0; gy < gridN; gy++) {
      for (let gx = 0; gx < gridN; gx++) {
        let sum = 0;
        let gradSum = 0;
        for (let dy = 0; dy < block; dy++) {
          const y = gy * block + dy;
          for (let dx = 0; dx < block; dx++) {
            const x = gx * block + dx;
            const idx = y * roiSize + x;
            sum += normGray[idx];
            if (x > 0 && x < roiSize - 1 && y > 0 && y < roiSize - 1) {
              const sx = normGray[idx + 1] - normGray[idx - 1];
              const sy = normGray[idx + roiSize] - normGray[idx - roiSize];
              gradSum += Math.hypot(sx, sy);
            }
          }
        }
        const cells = block * block;
        const pos = gy * gridN + gx;
        vec[pos] = sum / cells;
        vec[64 + pos] = gradSum / cells;
      }
    }

    // Zero-mean & L2 normalization for lighting/contrast robustness
    let mean = 0;
    for (let i = 0; i < 128; i++) mean += vec[i];
    mean /= 128;

    let normSq = 0;
    for (let i = 0; i < 128; i++) {
      vec[i] -= mean;
      normSq += vec[i] * vec[i];
    }
    const norm = Math.sqrt(normSq) + 1e-8;
    for (let i = 0; i < 128; i++) vec[i] /= norm;

    return Array.from(vec, (v) => Number(v.toFixed(5)));
  }

  renderEmbeddingHeatmap(vec, canvas) {
    if (!canvas || !vec) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    const cell = w / 8;
    ctx.clearRect(0, 0, w, h);

    for (let gy = 0; gy < 8; gy++) {
      for (let gx = 0; gx < 8; gx++) {
        const val = (vec[gy * 8 + gx] + vec[64 + gy * 8 + gx]) * 0.5;
        const t = Math.max(0, Math.min(1, (val + 0.18) / 0.36));
        const r = Math.round(30 + t * 210);
        const g = Math.round(50 + (1 - Math.abs(t - 0.5) * 2) * 165);
        const b = Math.round(235 - t * 140);
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(gx * cell, gy * cell, cell - 1, cell - 1);
      }
    }
  }

  enroll({ name, role, vector, thumb }) {
    const clean = name.trim();
    const existingIdx = this.registry.findIndex((p) => p.name.toLowerCase() === clean.toLowerCase());
    const record = {
      id: Date.now() + Math.random(),
      name: clean,
      role: role?.trim() || 'Verified Profile',
      vector,
      thumb,
      enrolledAt: new Date().toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit' }),
    };
    if (existingIdx >= 0) this.registry[existingIdx] = record;
    else this.registry.unshift(record);
    this.save();
    return record;
  }

  remove(id) {
    this.registry = this.registry.filter((p) => p.id !== id);
    this.save();
  }

  clear() {
    this.registry = [];
    this.save();
  }

  match(queryVec, thresholdPct = 76) {
    if (!this.registry.length) return { matched: false, name: 'Unknown Face', role: 'Not Enrolled', confidence: 0 };

    let best = null;
    let bestSim = -1;
    for (const entry of this.registry) {
      let dot = 0;
      for (let i = 0; i < 128; i++) dot += queryVec[i] * entry.vector[i];
      if (dot > bestSim) {
        bestSim = dot;
        best = entry;
      }
    }

    // Map cosine similarity [-1, 1] -> confidence [0, 99.8]
    const conf = Number(Math.max(0, Math.min(99.8, ((bestSim + 1) / 2) * 100)).toFixed(1));
    if (conf >= thresholdPct) {
      return { matched: true, name: best.name, role: best.role, confidence: conf };
    }
    return { matched: false, name: 'Unknown Face', role: 'Unrecognized', confidence: conf };
  }
}

export class RecognitionLogger {
  constructor() {
    this.logs = [];
    this.lastLoggedAt = {};
  }

  record(entry, cooldownMs = 4500) {
    const now = Date.now();
    const key = entry.name;
    if (this.lastLoggedAt[key] && now - this.lastLoggedAt[key] < cooldownMs) return false;
    this.lastLoggedAt[key] = now;
    this.logs.unshift({
      ...entry,
      time: new Date().toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
    });
    this.logs = this.logs.slice(0, 60);
    return true;
  }

  clear() {
    this.logs = [];
    this.lastLoggedAt = {};
  }

  toCSV() {
    const header = 'Timestamp,Identity,Status,ConfidencePct,LatencyMs,LightingStabilityPct';
    const rows = this.logs.map(
      (l) => `"${l.time}","${l.name}","${l.matched ? 'Recognized' : 'Unknown'}",${l.confidence},${l.latencyMs},${l.lightingStability}`
    );
    return [header, ...rows].join('\n');
  }
}

/**
 * Interactive Demo Subject Renderer — draws crisp, distinct animated portraits
 * so evaluators can test real detection, enrollment & lighting normalization with zero camera required.
 */
export const DEMO_SUBJECTS = [
  { id: 'nitish', name: 'Nitish Sharma', role: 'B.Tech CSE • Lead', skin: '#d9a482', hair: '#1e1b24', shirt: '#4f46e5', glasses: true, beard: true },
  { id: 'priya', name: 'Priya Verma', role: 'ML Engineer', skin: '#e3b496', hair: '#2c1d18', shirt: '#0d9488', glasses: false, beard: false },
  { id: 'arjun', name: 'Arjun Mehta', role: 'Security Analyst', skin: '#c48d6b', hair: '#171717', shirt: '#dc2626', glasses: false, beard: true },
  { id: 'visitor', name: 'Guest Visitor', role: 'Unenrolled Test', skin: '#e6be9a', hair: '#3b2618', shirt: '#d97706', glasses: true, beard: false },
];

export function drawDemoScene(ctx, w, h, subject, tSec, lightingBias = 0) {
  // Subtle studio background
  const bg = ctx.createLinearGradient(0, 0, w, h);
  bg.addColorStop(0, '#0f172a');
  bg.addColorStop(1, '#1e293b');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // Studio grid lines
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
  ctx.lineWidth = 1;
  for (let x = 0; x < w; x += 38) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
  for (let y = 0; y < h; y += 38) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

  // Subtle realistic head sway
  const cx = w * 0.5 + Math.sin(tSec * 1.1) * 14;
  const cy = h * 0.45 + Math.cos(tSec * 0.8) * 6;

  // Shoulders / torso
  ctx.fillStyle = subject.shirt;
  ctx.beginPath();
  ctx.ellipse(cx, cy + 160, 125, 95, 0, Math.PI, Math.PI * 2);
  ctx.fill();

  // Neck
  ctx.fillStyle = subject.skin;
  ctx.fillRect(cx - 24, cy + 62, 48, 42);

  // Hair silhouette behind head
  ctx.fillStyle = subject.hair;
  ctx.beginPath();
  ctx.ellipse(cx, cy - 12, 82, 96, 0, 0, Math.PI * 2);
  ctx.fill();

  // Face oval
  ctx.fillStyle = subject.skin;
  ctx.beginPath();
  ctx.ellipse(cx, cy, 72, 88, 0, 0, Math.PI * 2);
  ctx.fill();

  // Top hair fringe
  ctx.fillStyle = subject.hair;
  ctx.beginPath();
  ctx.ellipse(cx, cy - 58, 72, 34, 0, Math.PI, Math.PI * 2);
  ctx.fill();

  // Eyebrows
  ctx.strokeStyle = subject.hair;
  ctx.lineWidth = 4.5;
  ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(cx - 42, cy - 22); ctx.lineTo(cx - 14, cy - 24); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx + 14, cy - 24); ctx.lineTo(cx + 42, cy - 22); ctx.stroke();

  // Eyes
  ctx.fillStyle = '#ffffff';
  ctx.beginPath(); ctx.ellipse(cx - 28, cy - 8, 12, 7, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(cx + 28, cy - 8, 12, 7, 0, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#0f172a';
  ctx.beginPath(); ctx.arc(cx - 28, cy - 8, 4.5, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.arc(cx + 28, cy - 8, 4.5, 0, Math.PI * 2); ctx.fill();

  // Glasses if enabled
  if (subject.glasses) {
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 3;
    ctx.strokeRect(cx - 48, cy - 18, 38, 22);
    ctx.strokeRect(cx + 10, cy - 18, 38, 22);
    ctx.beginPath(); ctx.moveTo(cx - 10, cy - 8); ctx.lineTo(cx + 10, cy - 8); ctx.stroke();
  }

  // Nose
  ctx.strokeStyle = 'rgba(0,0,0,0.22)';
  ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(cx, cy - 4); ctx.lineTo(cx - 5, cy + 20); ctx.lineTo(cx + 6, cy + 22); ctx.stroke();

  // Beard / jawline accent
  if (subject.beard) {
    ctx.fillStyle = 'rgba(20, 20, 28, 0.28)';
    ctx.beginPath();
    ctx.arc(cx, cy + 28, 62, 0.15 * Math.PI, 0.85 * Math.PI);
    ctx.fill();
  }

  // Smile
  ctx.strokeStyle = '#7c2d12';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(cx, cy + 36, 20, 0.15 * Math.PI, 0.85 * Math.PI);
  ctx.stroke();

  // Simulate ambient lighting bias
  if (lightingBias !== 0) {
    ctx.fillStyle = lightingBias > 0
      ? `rgba(255, 255, 255, ${lightingBias / 110})`
      : `rgba(0, 0, 0, ${Math.abs(lightingBias) / 85})`;
    ctx.fillRect(0, 0, w, h);
  }

  return {
    x: Math.round(cx - 88),
    y: Math.round(cy - 102),
    w: 176,
    h: 204,
    method: 'Demo Optical Stream',
  };
}

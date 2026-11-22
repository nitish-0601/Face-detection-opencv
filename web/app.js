import {
  FramePreprocessor,
  FaceDetector,
  FaceRecognizer,
  RecognitionLogger,
  DEMO_SUBJECTS,
  drawDemoScene,
} from './cvEngine.js';

const preprocessor = new FramePreprocessor(128);
const detector = new FaceDetector();
const recognizer = new FaceRecognizer();
const logger = new RecognitionLogger();

// DOM Elements
const video = document.getElementById('webcamVideo');
const stageCanvas = document.getElementById('stageCanvas');
const stageCtx = stageCanvas.getContext('2d', { willReadFrequently: true });
const stageOverlay = document.getElementById('stageOverlay');

const pipeRaw = document.getElementById('pipeRaw');
const pipeGray = document.getElementById('pipeGray');
const pipeNorm = document.getElementById('pipeNorm');
const pipeFeat = document.getElementById('pipeFeat');

const kpiFps = document.getElementById('kpiFps');
const kpiMode = document.getElementById('kpiMode');
const kpiLatency = document.getElementById('kpiLatency');
const kpiEnrolled = document.getElementById('kpiEnrolled');
const kpiLight = document.getElementById('kpiLight');

const btnWebcam = document.getElementById('btnWebcam');
const btnDemo = document.getElementById('btnDemo');
const btnStop = document.getElementById('btnStop');
const btnDemoHero = document.getElementById('btnDemoHero');
const btnWebcamHero = document.getElementById('btnWebcamHero');
const photoUpload = document.getElementById('photoUpload');

const sliderThreshold = document.getElementById('sliderThreshold');
const valThreshold = document.getElementById('valThreshold');
const sliderLighting = document.getElementById('sliderLighting');
const valLighting = document.getElementById('valLighting');
const toggleNorm = document.getElementById('toggleNorm');

const demoBar = document.getElementById('demoBar');
const demoSubjectsEl = document.getElementById('demoSubjects');
const enrollForm = document.getElementById('enrollForm');
const enrollName = document.getElementById('enrollName');
const enrollRole = document.getElementById('enrollRole');
const enrollFeedback = document.getElementById('enrollFeedback');
const registryList = document.getElementById('registryList');
const logStream = document.getElementById('logStream');
const engineBadge = document.getElementById('engineBadge');
const themeToggle = document.getElementById('themeToggle');

let mode = 'idle'; // idle | webcam | demo | photo
let mediaStream = null;
let rafId = null;
let activeDemoSubject = DEMO_SUBJECTS[0];
let lastFrameTs = performance.now();
let lastCapturedFace = null; // { vector, thumb }
let uploadedImg = null;

// Seed 2 demo profiles automatically on first load so Demo Mode recognizes immediately
function seedDefaultDemoProfiles() {
  if (recognizer.registry.length > 0) return;
  const temp = document.createElement('canvas');
  temp.width = 760;
  temp.height = 440;
  const tctx = temp.getContext('2d', { willReadFrequently: true });

  for (const subj of DEMO_SUBJECTS.slice(0, 2)) {
    const bbox = drawDemoScene(tctx, 760, 440, subj, 0, 0);
    const prep = preprocessor.extractAndNormalize(temp, bbox, true);
    const vec = recognizer.computeEmbedding(prep.normalized, 128);
    recognizer.enroll({
      name: subj.name,
      role: subj.role,
      vector: vec,
      thumb: preprocessor.off.toDataURL('image/jpeg', 0.8),
    });
  }
}

function showFeedback(msg, isError = false) {
  enrollFeedback.textContent = msg;
  enrollFeedback.className = isError ? 'fv-feedback error' : 'fv-feedback';
  enrollFeedback.hidden = false;
  setTimeout(() => { enrollFeedback.hidden = true; }, 3500);
}

function renderRegistry() {
  kpiEnrolled.textContent = String(recognizer.registry.length);
  if (!recognizer.registry.length) {
    registryList.innerHTML = '<p style="font-size:12.5px;color:var(--muted);">No faces enrolled yet. Start Demo or Webcam and enroll a face above.</p>';
    return;
  }
  registryList.innerHTML = recognizer.registry.map((p) => `
    <div class="fv-reg-item">
      <img src="${p.thumb}" alt="${p.name}" />
      <div class="fv-reg-info">
        <b>${p.name}</b>
        <small>${p.role} • Enrolled ${p.enrolledAt}</small>
      </div>
      <button class="fv-reg-del" data-del="${p.id}" title="Remove">✕</button>
    </div>
  `).join('');

  registryList.querySelectorAll('[data-del]').forEach((btn) => {
    btn.addEventListener('click', () => {
      recognizer.remove(Number(btn.dataset.del));
      renderRegistry();
    });
  });
}

function renderLogs() {
  if (!logger.logs.length) {
    logStream.innerHTML = '<p style="font-size:12.5px;color:var(--muted);">No detection events logged yet. Start Webcam or Interactive Demo Mode.</p>';
    return;
  }
  logStream.innerHTML = logger.logs.map((l) => `
    <div class="fv-log-row ${l.matched ? 'matched' : 'unknown'}">
      <div>
        <b>${l.name}</b>
        <small>${l.time} • ${l.latencyMs}ms • Light ${l.lightingStability}%</small>
      </div>
      <span class="${l.matched ? 'fv-badge-emerald' : 'fv-badge-indigo'}">${l.confidence}%</span>
    </div>
  `).join('');
}

function renderDemoChips() {
  demoSubjectsEl.innerHTML = DEMO_SUBJECTS.map((s) => `
    <button type="button" class="fv-demo-chip ${s.id === activeDemoSubject.id ? 'active' : ''}" data-subj="${s.id}">
      ${s.name}
    </button>
  `).join('');

  demoSubjectsEl.querySelectorAll('[data-subj]').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeDemoSubject = DEMO_SUBJECTS.find((x) => x.id === btn.dataset.subj) || DEMO_SUBJECTS[0];
      renderDemoChips();
    });
  });
}

function stopStream() {
  if (rafId) cancelAnimationFrame(rafId);
  rafId = null;
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  mode = 'idle';
  btnStop.disabled = true;
  demoBar.hidden = true;
  stageOverlay.hidden = false;
  kpiFps.textContent = '0.0 FPS';
  kpiMode.textContent = 'Standby';
}

async function processSingleFrame(tMs) {
  const t0 = performance.now();
  const w = stageCanvas.width;
  const h = stageCanvas.height;
  const lightingBias = Number(sliderLighting.value);
  const threshold = Number(sliderThreshold.value);
  const useNorm = toggleNorm.checked;

  let boxes = [];

  if (mode === 'webcam' && video.readyState >= 2) {
    stageCtx.save();
    stageCtx.scale(-1, 1);
    stageCtx.drawImage(video, -w, 0, w, h);
    stageCtx.restore();
    if (lightingBias !== 0) {
      stageCtx.fillStyle = lightingBias > 0
        ? `rgba(255,255,255,${lightingBias / 110})`
        : `rgba(0,0,0,${Math.abs(lightingBias) / 85})`;
      stageCtx.fillRect(0, 0, w, h);
    }
    boxes = await detector.detect(stageCanvas);
  } else if (mode === 'demo') {
    const demoBox = drawDemoScene(stageCtx, w, h, activeDemoSubject, tMs / 1000, lightingBias);
    boxes = [demoBox];
  } else if (mode === 'photo' && uploadedImg) {
    stageCtx.fillStyle = '#020617';
    stageCtx.fillRect(0, 0, w, h);
    const ratio = Math.min(w / uploadedImg.width, h / uploadedImg.height);
    const dw = uploadedImg.width * ratio;
    const dh = uploadedImg.height * ratio;
    stageCtx.drawImage(uploadedImg, (w - dw) / 2, (h - dh) / 2, dw, dh);
    if (lightingBias !== 0) {
      stageCtx.fillStyle = lightingBias > 0
        ? `rgba(255,255,255,${lightingBias / 110})`
        : `rgba(0,0,0,${Math.abs(lightingBias) / 85})`;
      stageCtx.fillRect(0, 0, w, h);
    }
    boxes = await detector.detect(stageCanvas);
    if (!boxes.length) {
      // Center portrait fallback if photo has unusual lighting
      boxes = [{ x: Math.round(w * 0.34), y: Math.round(h * 0.14), w: Math.round(w * 0.32), h: Math.round(h * 0.62), method: 'Portrait ROI Fallback' }];
    }
  }

  let latestLight = 98.0;

  for (let i = 0; i < boxes.length; i++) {
    const box = boxes[i];
    const prep = preprocessor.extractAndNormalize(stageCanvas, box, useNorm);
    const vec = recognizer.computeEmbedding(prep.normalized, 128);
    const match = recognizer.match(vec, threshold);
    const latencyMs = Number((performance.now() - t0).toFixed(1));
    latestLight = Number(prep.lightingStability.toFixed(1));

    if (i === 0) {
      lastCapturedFace = {
        vector: vec,
        thumb: preprocessor.off.toDataURL('image/jpeg', 0.85),
      };
      // Update 4-Stage Pipeline Inspector Canvases
      pipeRaw.getContext('2d').putImageData(prep.rawImage, 0, 0);
      preprocessor.renderGrayToCanvas(prep.gray, pipeGray);
      preprocessor.renderGrayToCanvas(prep.normalized, pipeNorm);
      recognizer.renderEmbeddingHeatmap(vec, pipeFeat);
    }

    // Draw HUD Bounding Box & Corner Brackets
    const color = match.matched ? '#10b981' : '#f59e0b';
    stageCtx.strokeStyle = color;
    stageCtx.lineWidth = 2.5;
    stageCtx.strokeRect(box.x, box.y, box.w, box.h);

    // Label pill
    const label = `${match.name} • ${match.confidence}%`;
    stageCtx.font = '600 13px Inter, sans-serif';
    const textW = stageCtx.measureText(label).width + 18;
    const pillY = Math.max(8, box.y - 30);
    stageCtx.fillStyle = color;
    stageCtx.fillRect(box.x, pillY, textW, 24);
    stageCtx.fillStyle = '#ffffff';
    stageCtx.fillText(label, box.x + 9, pillY + 16);

    // Log recognized/unknown events automatically
    if (logger.record({
      name: match.name,
      matched: match.matched,
      confidence: match.confidence,
      latencyMs,
      lightingStability: latestLight,
    })) {
      renderLogs();
    }
  }

  // HUD Top Overlay
  const dt = Math.max(1, tMs - lastFrameTs);
  lastFrameTs = tMs;
  const fps = mode === 'photo' ? 60 : Math.min(60, 1000 / dt);
  const latencyNow = Number((performance.now() - t0).toFixed(1));

  kpiFps.textContent = mode === 'photo' ? 'Static' : `${fps.toFixed(1)} FPS`;
  kpiLatency.textContent = `${latencyNow} ms`;
  kpiLight.textContent = `${latestLight}%`;

  stageCtx.fillStyle = 'rgba(2, 6, 23, 0.72)';
  stageCtx.fillRect(12, 12, 315, 28);
  stageCtx.fillStyle = '#e2e8f0';
  stageCtx.font = '600 12px "JetBrains Mono", monospace';
  stageCtx.fillText(`FACEVISION AI | ${boxes.length} FACE(S) | ${latencyNow}ms`, 20, 30);
}

async function loop(tMs) {
  if (mode === 'idle') return;
  await processSingleFrame(tMs);
  if (mode === 'webcam' || mode === 'demo') {
    rafId = requestAnimationFrame(loop);
  }
}

async function startWebcam() {
  stopStream();
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ video: { width: 760, height: 440, facingMode: 'user' }, audio: false });
    video.srcObject = mediaStream;
    await video.play();
    mode = 'webcam';
    stageOverlay.hidden = true;
    btnStop.disabled = false;
    kpiMode.textContent = 'Live Webcam Stream';
    rafId = requestAnimationFrame(loop);
  } catch {
    showFeedback('Webcam permission blocked or unavailable — launching Interactive Demo Mode instead!', true);
    startDemoMode();
  }
}

function startDemoMode() {
  stopStream();
  mode = 'demo';
  stageOverlay.hidden = true;
  btnStop.disabled = false;
  demoBar.hidden = false;
  kpiMode.textContent = 'Interactive Demo Studio';
  renderDemoChips();
  rafId = requestAnimationFrame(loop);
}

// Event Listeners
btnWebcam.addEventListener('click', startWebcam);
btnWebcamHero.addEventListener('click', startWebcam);
btnDemo.addEventListener('click', startDemoMode);
btnDemoHero.addEventListener('click', startDemoMode);
btnStop.addEventListener('click', stopStream);

photoUpload.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const img = new Image();
  img.onload = async () => {
    stopStream();
    uploadedImg = img;
    mode = 'photo';
    stageOverlay.hidden = true;
    btnStop.disabled = false;
    kpiMode.textContent = 'Uploaded Photo Analysis';
    await processSingleFrame(performance.now());
  };
  img.src = URL.createObjectURL(file);
  e.target.value = '';
});

sliderThreshold.addEventListener('input', () => {
  valThreshold.textContent = `${sliderThreshold.value}%`;
  if (mode === 'photo') processSingleFrame(performance.now());
});

sliderLighting.addEventListener('input', () => {
  const v = Number(sliderLighting.value);
  valLighting.textContent = v === 0 ? 'Balanced (0%)' : v > 0 ? `High Glare (+${v}%)` : `Low Light (${v}%)`;
  if (mode === 'photo') processSingleFrame(performance.now());
});

toggleNorm.addEventListener('change', () => {
  if (mode === 'photo') processSingleFrame(performance.now());
});

enrollForm.addEventListener('submit', (e) => {
  e.preventDefault();
  if (!lastCapturedFace) {
    showFeedback('Start Webcam, Demo Mode, or upload a photo first so a face is detected.', true);
    return;
  }
  const name = enrollName.value.trim();
  if (!name) return;
  recognizer.enroll({
    name,
    role: enrollRole.value.trim() || 'Verified Profile',
    vector: lastCapturedFace.vector,
    thumb: lastCapturedFace.thumb,
  });
  enrollName.value = '';
  enrollRole.value = '';
  renderRegistry();
  showFeedback(`Enrolled "${name}" (128-dim L2 feature vector locked)!`);
  if (mode === 'photo') processSingleFrame(performance.now());
});

document.getElementById('btnClearRegistry').addEventListener('click', () => {
  recognizer.clear();
  renderRegistry();
  showFeedback('Registry cleared.');
});

document.getElementById('btnClearLogs').addEventListener('click', () => {
  logger.clear();
  renderLogs();
});

document.getElementById('btnExportCsv').addEventListener('click', () => {
  const csv = logger.toCSV();
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `facevision-recognition-logs-${Date.now()}.csv`;
  a.click();
});

themeToggle.addEventListener('click', () => {
  const html = document.documentElement;
  const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', next);
  themeToggle.textContent = next === 'dark' ? '☀️' : '🌙';
});

// Probe optional local Python OpenCV Flask backend
fetch('http://127.0.0.1:5001/api/health', { signal: AbortSignal.timeout(1200) })
  .then((r) => r.ok ? r.json() : null)
  .then((data) => {
    if (data?.status === 'online') {
      engineBadge.innerHTML = '<span class="fv-dot"></span> Python OpenCV Backend Connected';
    }
  })
  .catch(() => {});

// Initialize
seedDefaultDemoProfiles();
renderRegistry();
renderLogs();

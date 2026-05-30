// ════════════════════════════════════════════════════════════════
// PneumoVision AI — Frontend Logic
// ResNet18 · Flask Backend · 4-class classification
// Classes: No Disease | Bacterial Pneumonia | Viral Pneumonia | Non-Xray Gray Image
// ════════════════════════════════════════════════════════════════

'use strict';

// ─── Config ───────────────────────────────────────────────────────
const API_BASE    = 'http://localhost:5050';
const HEALTH_POLL = 8000;  // ms between health pings

// Class metadata for display
const CLASS_META = {
  'No Disease': {
    icon:     '✅',
    state:    'state-nodisease',
    color:    '#10b981',
    sub:      'No pathological findings detected in the lung fields.',
    arcColor: '#10b981',
  },
  'Bacterial Pneumonia': {
    icon:     '🦠',
    state:    'state-bacterial',
    color:    '#ef4444',
    sub:      'Bacterial pulmonary infiltrates detected. Consult a physician.',
    arcColor: '#ef4444',
  },
  'Viral Pneumonia': {
    icon:     '🫁',
    state:    'state-viral',
    color:    '#f59e0b',
    sub:      'Viral pneumonia pattern detected. Seek medical evaluation.',
    arcColor: '#f59e0b',
  },
  'Non-Xray Gray Image': {
    icon:     '🚫',
    state:    'state-nonxray',
    color:    '#64748b',
    sub:      'Image does not appear to be a chest radiograph.',
    arcColor: '#64748b',
  },
};

// ─── State ────────────────────────────────────────────────────────
const APP = {
  serverOnline:  false,
  deviceInfo:    'cpu',
  lastFile:      null,
  gradcamData:   null,   // base64 JPEG string from server
  gradcamVisible: false,
};

// ─── DOM Refs ─────────────────────────────────────────────────────
const $  = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const viewUpload    = $('#view-upload');
const viewAnalysis  = $('#view-analysis');
const dropzone      = $('#upload-dropzone');
const fileInput     = $('#file-input');
const statusDot     = $('#status-dot');
const statusLabel   = $('#status-label');
const scanFx        = $('#scan-fx');
const loadingSub    = $('#loading-sub');
const resultsLoading= $('#results-loading');
const resultsBody   = $('#results-body');
const resultsError  = $('#results-error');
const btnNewScan    = $('#btn-new-scan');
const btnToggleCam  = $('#btn-toggle-cam');
const btnRetry      = $('#btn-retry');
const alertModal    = $('#alert-modal');
const btnModalOk    = $('#btn-modal-ok');
const gradcamOverlay= $('#gradcam-overlay');
const xrayPreview   = $('#xray-preview');
const confArc       = $('#confidence-arc');

// ─── Initialise ───────────────────────────────────────────────────
initParticleCanvas();
setupUpload();
checkServerHealth();
setInterval(checkServerHealth, HEALTH_POLL);

btnNewScan.addEventListener('click', resetToUpload);
btnRetry.addEventListener('click', resetToUpload);
btnModalOk.addEventListener('click', dismissModal);
btnToggleCam.addEventListener('click', toggleGradCam);

// Close modal on backdrop click
alertModal.addEventListener('click', (e) => {
  if (e.target === alertModal) dismissModal();
});

// Keyboard: Escape closes modal
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !alertModal.classList.contains('hidden')) dismissModal();
});

// ════════════════════════════════════════════════════════════════
// SERVER HEALTH CHECK
// ════════════════════════════════════════════════════════════════
async function checkServerHealth() {
  statusDot.className   = 'status-dot pulse';
  statusLabel.textContent = 'Connecting...';

  try {
    const res  = await fetch('/health', { signal: AbortSignal.timeout(5000) });
    const data = await res.json();

    if (data.status === 'ok' && data.model_loaded) {
      statusDot.className   = 'status-dot online';
      statusLabel.textContent = 'Model Ready';
      APP.serverOnline = true;
      APP.deviceInfo   = data.device || 'cpu';
      $('#info-device').textContent = APP.deviceInfo.toUpperCase();
      $('#info-model').textContent  = data.model || 'MobileNetV2';
    } else {
      throw new Error('Model not loaded');
    }
  } catch {
    statusDot.className   = 'status-dot offline';
    statusLabel.textContent = 'Server Offline';
    APP.serverOnline = false;
  }
}

// ════════════════════════════════════════════════════════════════
// FILE UPLOAD & DRAG-DROP
// ════════════════════════════════════════════════════════════════
function setupUpload() {
  // Click on dropzone → open file picker (handled by <input> already)
  dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) handleFile(e.target.files[0]);
  });

  // Drag and drop
  dropzone.addEventListener('dragover',  (e) => { e.preventDefault(); dropzone.classList.add('drag-over'); });
  dropzone.addEventListener('dragleave', ()  => dropzone.classList.remove('drag-over'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag-over');
    if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
  });
}

// ─── Handle selected file ─────────────────────────────────────────
function handleFile(file) {
  // File type check
  if (!file.type.startsWith('image/')) {
    showModal('Invalid File Type', 'Please upload a valid image file (JPG, PNG, JPEG). Only standard image formats are accepted.');
    return;
  }

  // File size check (max 20 MB)
  if (file.size > 20 * 1024 * 1024) {
    showModal('File Too Large', 'The selected file exceeds 20 MB. Please use a smaller image.');
    return;
  }

  // Server check
  if (!APP.serverOnline) {
    showModal('Server Offline', 'The Flask AI server is not running. Please start it using start_server.bat, then try again.');
    return;
  }

  APP.lastFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    const imgDataUrl = e.target.result;
    const img = new Image();
    img.onload = () => {
      // Quick client-side color check — reject brightly-colored images
      if (isColorImage(img)) {
        showModal(
          'Colored Image Detected',
          'Chest X-rays are always grayscale. The uploaded image appears to contain significant color channels, suggesting it is not a medical radiograph. Please upload a monochrome chest X-ray image.'
        );
        return;
      }
      beginAnalysis(imgDataUrl, file);
    };
    img.src = imgDataUrl;
  };
  reader.readAsDataURL(file);
}

// ─── Quick client-side grayscale check ────────────────────────────
function isColorImage(img) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 80;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(img, 0, 0, 80, 80);
  const d = ctx.getImageData(0, 0, 80, 80).data;
  let colorPixels = 0;
  for (let i = 0; i < d.length; i += 4) {
    if (Math.abs(d[i] - d[i+1]) > 30 || Math.abs(d[i] - d[i+2]) > 30) colorPixels++;
  }
  return (colorPixels / (80 * 80)) > 0.10;
}

// ════════════════════════════════════════════════════════════════
// ANALYSIS VIEW
// ════════════════════════════════════════════════════════════════
function beginAnalysis(imgDataUrl, file) {
  // Switch views
  viewUpload.classList.remove('active');
  viewAnalysis.classList.add('active');

  // Populate image
  xrayPreview.src = imgDataUrl;
  gradcamOverlay.classList.add('hidden');
  gradcamOverlay.classList.remove('visible');
  APP.gradcamData    = null;
  APP.gradcamVisible = false;
  btnToggleCam.classList.add('hidden');
  btnToggleCam.classList.remove('cam-active');

  // File meta
  $('#meta-name').textContent   = truncate(file.name, 28);
  $('#meta-size').textContent   = fmtSize(file.size);
  $('#meta-status').textContent = 'Processing...';
  $('#time-badge').textContent  = '...';

  // Show loading state
  showState('loading');
  scanFx.classList.add('active');
  showViewportStatus('Preprocessing image...');
  setLoadingStep(1);

  runInference(file);
}

// ════════════════════════════════════════════════════════════════
// INFERENCE (Flask API call)
// ════════════════════════════════════════════════════════════════
async function runInference(file) {
  const t0 = performance.now();

  try {
    // Step indicators
    await sleep(400);
    setLoadingStep(2);
    loadingSub.textContent = 'Normalizing pixel values...';
    showViewportStatus('Normalizing → Tensor (1×3×224×224)...');

    await sleep(300);
    setLoadingStep(3);
    loadingSub.textContent = 'Running ResNet18 inference...';
    showViewportStatus('Executing forward pass...');

    // Build form data
    const formData = new FormData();
    formData.append('image', file);

    const res = await fetch('/predict', {
      method:  'POST',
      body:    formData,
      signal:  AbortSignal.timeout(60000),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
      throw new Error(errData.error || `Server returned HTTP ${res.status}`);
    }

    setLoadingStep(4);
    loadingSub.textContent = 'Generating Grad-CAM heatmap...';
    showViewportStatus('Computing Grad-CAM activations...');
    await sleep(200);

    const data    = await res.json();
    const elapsed = ((performance.now() - t0) / 1000).toFixed(2);

    // Store grad-cam
    if (data.gradcam) {
      APP.gradcamData = data.gradcam;
      gradcamOverlay.src = `data:image/jpeg;base64,${data.gradcam}`;
      gradcamOverlay.classList.remove('hidden');
      btnToggleCam.classList.remove('hidden');
      $('#info-gradcam').textContent = 'Available';
    } else {
      $('#info-gradcam').textContent = 'N/A';
    }

    scanFx.classList.remove('active');
    hideViewportStatus();
    $('#meta-status').textContent = 'Complete';
    $('#time-badge').textContent  = `${elapsed}s`;
    $('#info-device').textContent = APP.deviceInfo.toUpperCase();

    displayResults(data);

  } catch (err) {
    console.error('[PneumoVision] Inference error:', err);
    scanFx.classList.remove('active');
    hideViewportStatus();
    $('#meta-status').textContent = 'Error';
    $('#time-badge').textContent  = 'Error';
    showState('error');
    $('#err-title').textContent = 'Analysis Failed';
    $('#err-desc').textContent  = err.message || 'Could not reach the Flask server. Make sure start_server.bat is running.';
  }
}

// ════════════════════════════════════════════════════════════════
// DISPLAY RESULTS
// ════════════════════════════════════════════════════════════════
function displayResults(data) {
  const pred  = data.prediction;
  const conf  = data.confidence;
  const probs = data.probabilities || {};

  // If Non-Xray predicted by server, show modal and reset
  if (pred === 'Non-Xray Gray Image') {
    resetToUpload();
    showModal(
      'Non-X-Ray Image Detected',
      'The AI model analyzed this image with high confidence and concluded it is not a chest X-ray. Please upload a valid frontal chest radiograph (PA or AP projection).'
    );
    return;
  }

  showState('body');

  // ── Diagnosis card ──
  const meta = CLASS_META[pred] || CLASS_META['Bacterial Pneumonia'];
  const card = $('#diagnosis-card');
  card.className = 'diagnosis-card ' + meta.state;

  $('#diag-icon-ring').style.color = meta.color;
  $('#diag-icon').textContent      = meta.icon;
  $('#diag-name').textContent      = pred;
  $('#diag-sub').textContent       = meta.sub;

  // Confidence arc (circumference ≈ 157)
  const offset = 157 - (157 * conf / 100);
  confArc.style.strokeDashoffset = offset;
  confArc.style.color            = meta.arcColor;
  $('#diag-pct').textContent     = `${conf.toFixed(0)}%`;

  // ── Probability bars ──
  // Delay must exceed one paint frame after showState('body') makes the panel
  // visible — otherwise the CSS width transition fires while the element is
  // still hidden and the bars stay at 0%.
  setTimeout(() => {
    setBar('nodisease', probs['No Disease']           ?? 0);
    setBar('bacterial', probs['Bacterial Pneumonia']  ?? 0);
    setBar('viral',     probs['Viral Pneumonia']      ?? 0);
    setBar('nonxray',   probs['Non-Xray Gray Image']  ?? 0);
  }, 300);
}

function setBar(key, pct) {
  const bar = $(`#bar-${key}`);
  const lbl = $(`#pct-${key}`);
  const trk = bar?.closest('.conf-track');
  if (bar) bar.style.width = pct + '%';
  if (lbl) lbl.textContent = pct.toFixed(1) + '%';
  if (trk) trk.setAttribute('aria-valuenow', Math.round(pct));
}

// ════════════════════════════════════════════════════════════════
// GRAD-CAM TOGGLE
// ════════════════════════════════════════════════════════════════
function toggleGradCam() {
  if (!APP.gradcamData) return;

  APP.gradcamVisible = !APP.gradcamVisible;

  if (APP.gradcamVisible) {
    gradcamOverlay.classList.add('visible');
    gradcamOverlay.classList.remove('hidden');
    btnToggleCam.classList.add('cam-active');
    btnToggleCam.title = 'Hide Grad-CAM heatmap';
  } else {
    gradcamOverlay.classList.remove('visible');
    btnToggleCam.classList.remove('cam-active');
    btnToggleCam.title = 'Show Grad-CAM heatmap';
  }
}

// ════════════════════════════════════════════════════════════════
// MODAL
// ════════════════════════════════════════════════════════════════
function showModal(title, desc, isInfo = false) {
  const box = $('#modal-box');
  $('#modal-title').textContent = title;
  $('#modal-desc').textContent  = desc;
  box.classList.toggle('modal-info', isInfo);
  alertModal.classList.remove('hidden');
  btnModalOk.focus();
}

function dismissModal() {
  alertModal.classList.add('hidden');
}

// ════════════════════════════════════════════════════════════════
// STATE MANAGEMENT
// ════════════════════════════════════════════════════════════════
function showState(state) {
  const states = { loading: resultsLoading, body: resultsBody, error: resultsError };
  for (const [key, el] of Object.entries(states)) {
    if (!el) continue;
    if (key === state) {
      el.classList.remove('hidden');
      el.classList.add('active');
    } else {
      el.classList.add('hidden');
      el.classList.remove('active');
    }
  }
}

function setLoadingStep(step) {
  for (let i = 1; i <= 4; i++) {
    const el = $(`#lstep-${i}`);
    if (el) el.classList.toggle('active', i === step);
  }
}

function resetToUpload() {
  viewAnalysis.classList.remove('active');
  viewUpload.classList.add('active');
  fileInput.value = '';
  APP.lastFile      = null;
  APP.gradcamData   = null;
  APP.gradcamVisible = false;

  scanFx.classList.remove('active');
  btnToggleCam.classList.add('hidden');
  btnToggleCam.classList.remove('cam-active');

  setBar('nodisease', 0);
  setBar('bacterial', 0);
  setBar('viral',     0);
  setBar('nonxray',   0);

  confArc.style.strokeDashoffset = 157;
  $('#diag-icon').textContent   = '—';
  $('#diag-name').textContent   = '—';
  $('#diag-pct').textContent    = '0%';
  $('#diag-sub').textContent    = '—';
  $('#time-badge').textContent  = '—';
  $('#meta-status').textContent = '—';

  showState('loading');
  hideViewportStatus();

  if (alertModal && !alertModal.classList.contains('hidden')) dismissModal();
}

function showViewportStatus(text) {
  const vs = $('#viewport-status');
  if (!vs) return;
  $('#viewport-status-text').textContent = text;
  vs.classList.add('visible');
}

function hideViewportStatus() {
  const vs = $('#viewport-status');
  if (vs) vs.classList.remove('visible');
}

// ════════════════════════════════════════════════════════════════
// UTILITIES
// ════════════════════════════════════════════════════════════════
function fmtSize(bytes) {
  if (bytes < 1024)     return bytes + ' B';
  if (bytes < 1048576)  return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / 1048576).toFixed(1) + ' MB';
}

function truncate(str, max) {
  return str.length > max ? str.slice(0, max - 3) + '...' : str;
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

// ════════════════════════════════════════════════════════════════
// ANIMATED PARTICLE CANVAS
// ════════════════════════════════════════════════════════════════
function initParticleCanvas() {
  const canvas = $('#bg-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  let W, H, particles = [];

  function resize() {
    W = canvas.width  = window.innerWidth;
    H = canvas.height = window.innerHeight;
  }
  resize();
  window.addEventListener('resize', resize);

  const COUNT = 55;
  const COLORS = ['56,189,248', '37,99,235', '16,185,129'];

  for (let i = 0; i < COUNT; i++) {
    particles.push({
      x:   Math.random() * window.innerWidth,
      y:   Math.random() * window.innerHeight,
      vx:  (Math.random() - 0.5) * 0.22,
      vy:  (Math.random() - 0.5) * 0.22,
      r:   Math.random() * 1.6 + 0.4,
      o:   Math.random() * 0.22 + 0.04,
      c:   COLORS[Math.floor(Math.random() * COLORS.length)],
    });
  }

  const LINK_DIST  = 140;
  const LINK_ALPHA = 0.055;

  function draw() {
    ctx.clearRect(0, 0, W, H);

    // Draw particles
    for (const p of particles) {
      p.x += p.vx; p.y += p.vy;
      if (p.x < 0) p.x = W; else if (p.x > W) p.x = 0;
      if (p.y < 0) p.y = H; else if (p.y > H) p.y = 0;

      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${p.c},${p.o})`;
      ctx.fill();
    }

    // Draw connections
    for (let i = 0; i < particles.length; i++) {
      for (let j = i + 1; j < particles.length; j++) {
        const dx   = particles[i].x - particles[j].x;
        const dy   = particles[i].y - particles[j].y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < LINK_DIST) {
          ctx.beginPath();
          ctx.moveTo(particles[i].x, particles[i].y);
          ctx.lineTo(particles[j].x, particles[j].y);
          ctx.strokeStyle = `rgba(56,189,248,${LINK_ALPHA * (1 - dist / LINK_DIST)})`;
          ctx.lineWidth   = 0.5;
          ctx.stroke();
        }
      }
    }

    requestAnimationFrame(draw);
  }
  draw();
}
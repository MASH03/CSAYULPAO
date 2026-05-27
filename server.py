"""
PneumoVision AI - Flask Backend Server
ResNet18 | 4 classes: No Disease | Bacterial Pneumonia | Viral Pneumonia | Non-Xray Gray Image
Includes: /health, /predict (with optional Grad-CAM overlay)
"""

import io
import os
import sys
import base64
import traceback

# Fix Windows terminal encoding
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import cv2

# ─────────────────────────────────────
# Configuration
# ─────────────────────────────────────
MODEL_PATH  = r"C:\Users\yulve\Desktop\pneumonia_model_download (1)\pneumonia_model_weights.pth"
CLASS_NAMES = ["No Disease", "Bacterial Pneumonia", "Viral Pneumonia", "Non-Xray Gray Image"]
IMG_SIZE    = 224
PORT        = 5050
HOST        = "0.0.0.0"

# ─────────────────────────────────────
# Flask App
# ─────────────────────────────────────
app = Flask(__name__)
CORS(app)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = None

# ─────────────────────────────────────
# Model Loading
# ─────────────────────────────────────
def load_model():
    global model
    print(f"[PneumoVision] Loading ResNet18 from: {MODEL_PATH}")
    print(f"[PneumoVision] Device: {device}")
    try:
        model = models.resnet18(weights=None)
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, len(CLASS_NAMES))
        )
        state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        print("[PneumoVision] ✓ Model loaded successfully!")

        # Sanity check
        dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE).to(device)
        with torch.no_grad():
            out = model(dummy)
        print(f"[PneumoVision] ✓ Sanity check passed – output shape: {out.shape}")
        return True
    except Exception as e:
        print(f"[PneumoVision] ✗ Model load failed: {e}")
        traceback.print_exc()
        return False

# ─────────────────────────────────────
# Preprocessing Pipeline
# ─────────────────────────────────────
preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])

def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """Convert raw bytes to a model-ready tensor (1, 3, 224, 224)."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return preprocess(image).unsqueeze(0).to(device)

# ─────────────────────────────────────
# Grad-CAM
# ─────────────────────────────────────
def generate_gradcam(tensor: torch.Tensor, target_class: int):
    """
    Generate a Grad-CAM activation map for MobileNetV2.
    Uses retain_grad() called INSIDE the forward hook (before backward)
    so gradient is available on the intermediate feature tensor.
    Returns a (H, W) numpy float32 array in [0, 1].
    """
    saved_feat = []

    def fwd_hook(module, inp, out):
        # Call retain_grad HERE — before backward — so grad is preserved
        out.retain_grad()
        saved_feat.append(out)

    # Hook the last conv layer in ResNet18's final residual block
    target_layer = model.layer4[-1].conv2   # Conv2d(512 → 512)
    h = target_layer.register_forward_hook(fwd_hook)

    model.zero_grad()
    output = model(tensor)
    h.remove()

    if not saved_feat:
        print("[GradCAM] No feature captured by forward hook")
        return None

    feat = saved_feat[0]   # (1, 1280, H', W')

    # Backward on target class score
    score = output[0, target_class]
    score.backward()

    grad = feat.grad
    if grad is None:
        print("[GradCAM] feat.grad is None after backward — retain_grad may have failed")
        return None

    # Grad-CAM: global-average-pool gradients → channel weights
    weights = grad.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
    cam     = F.relu((weights * feat).sum(dim=1))   # (1, H', W')
    cam     = cam.squeeze().cpu().detach().numpy().astype(np.float32)

    mn, mx = cam.min(), cam.max()
    cam = (cam - mn) / (mx - mn + 1e-8)
    return cam

def overlay_heatmap(image_bytes: bytes, cam: np.ndarray, alpha: float = 0.45) -> str:
    """
    Superimpose the Grad-CAM heatmap on the original image.
    Returns a JPEG encoded as a base64 string.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_np = np.array(img, dtype=np.float32)

    cam_resized = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    overlay = np.clip(alpha * heatmap_rgb + (1.0 - alpha) * img_np, 0, 255).astype(np.uint8)

    pil_out = Image.fromarray(overlay)
    buf     = io.BytesIO()
    pil_out.save(buf, format="JPEG", quality=88)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

# ─────────────────────────────────────
# Routes
# ─────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    """Health check + metadata."""
    return jsonify({
        "status":       "ok",
        "model_loaded": model is not None,
        "device":       str(device),
        "classes":      CLASS_NAMES,
        "model":        "ResNet18",
        "input_size":   IMG_SIZE,
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST multipart/form-data with field 'image'.
    Returns JSON with prediction, confidence, per-class probabilities, and Grad-CAM.
    """
    if model is None:
        return jsonify({"error": "Model not loaded. Check server logs."}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image file provided. Use form field name 'image'."}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    try:
        image_bytes = file.read()
        tensor      = preprocess_image(image_bytes)

        # ── Inference ──
        with torch.no_grad():
            logits = model(tensor)
            probs  = torch.softmax(logits, dim=1)[0].tolist()

        top_idx = int(max(range(len(probs)), key=lambda i: probs[i]))

        # ── Grad-CAM (skip for Non-Xray class = index 3) ──
        gradcam_b64 = None
        if top_idx != 3:
            try:
                with torch.enable_grad():
                    cam = generate_gradcam(tensor, top_idx)
                if cam is not None:
                    gradcam_b64 = overlay_heatmap(image_bytes, cam)
            except Exception as cam_err:
                print(f"[GradCAM] Warning – skipped: {cam_err}")

        result = {
            "prediction":    CLASS_NAMES[top_idx],
            "class_index":   top_idx,
            "confidence":    round(probs[top_idx] * 100, 2),
            "probabilities": {
                CLASS_NAMES[i]: round(probs[i] * 100, 2)
                for i in range(len(CLASS_NAMES))
            },
            "gradcam": gradcam_b64,
        }
        return jsonify(result)

    except Exception as e:
        print(f"[PneumoVision] Prediction error: {e}")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────
# Entry Point
# ─────────────────────────────────────
if __name__ == "__main__":
    ok = load_model()
    if not ok:
        print("[PneumoVision] ⚠ Starting without model – predictions will fail.")
    print(f"\n[PneumoVision] ▶ Server:  http://localhost:{PORT}")
    print(f"[PneumoVision]   Health:  GET  http://localhost:{PORT}/health")
    print(f"[PneumoVision]   Predict: POST http://localhost:{PORT}/predict\n")
    app.run(host=HOST, port=PORT, debug=False)

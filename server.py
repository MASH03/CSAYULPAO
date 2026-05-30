"""
PneumoVision AI - Flask Backend Server
MobileNetV2 | CUDA Enabled | Grad-CAM Support
"""

import io
import sys
import base64
import traceback

# Fix Windows terminal encoding
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

import cv2

# ─────────────────────────────────────
# Configuration
# ─────────────────────────────────────
MODEL_PATH = r"C:\Users\Elon\Desktop\yulpao\CSAYULPAO\pneumonia_model_full.pth"

IMG_SIZE = 224
PORT = 5050
HOST = "0.0.0.0"

# CHANGE THIS AFTER SEEING OUTPUT SHAPE
CLASS_NAMES = [
    "No Disease",
    "Bacterial Pneumonia",
    "Viral Pneumonia",
    "Non-Xray Gray Image"
]

# ─────────────────────────────────────
# Flask App
# ─────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────
# CUDA
# ─────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"[PneumoVision] CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"[PneumoVision] GPU: {torch.cuda.get_device_name(0)}")

model = None

# ─────────────────────────────────────
# Load Model
# ─────────────────────────────────────
def load_model():
    global model

    print(f"[PneumoVision] Loading model from: {MODEL_PATH}")
    print(f"[PneumoVision] Device: {device}")

    try:

        # LOAD FULL MODEL
        model = torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=False
        )

        # MOVE TO CUDA
        model = model.to(device)

        # EVAL MODE
        model.eval()

        print("[PneumoVision] ✓ Model loaded successfully!")
        print("MODEL TYPE:", type(model))
        print("MODEL DEVICE:", next(model.parameters()).device)

        # SANITY CHECK
        dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE).to(device)

        with torch.no_grad():
            out = model(dummy)

        print("Output shape:", out.shape)
        print("Number of output classes:", out.shape[1])

        return True

    except Exception as e:
        print(f"[PneumoVision] ✗ Model load failed: {e}")
        traceback.print_exc()
        return False

# ─────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────
preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    ),
])

def preprocess_image(image_bytes: bytes):

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    tensor = preprocess(image).unsqueeze(0)

    # MOVE TO CUDA
    tensor = tensor.to(device)

    return tensor

# ─────────────────────────────────────
# Grad-CAM
# ─────────────────────────────────────
def generate_gradcam(tensor, target_class):

    saved_feat = []

    def fwd_hook(module, inp, out):

        out.retain_grad()
        saved_feat.append(out)

    # MobileNetV2 last feature layer
    target_layer = model.features[-1]

    handle = target_layer.register_forward_hook(fwd_hook)

    model.zero_grad()

    output = model(tensor)

    handle.remove()

    if len(saved_feat) == 0:
        print("[GradCAM] No features captured")
        return None

    feat = saved_feat[0]

    score = output[0, target_class]

    score.backward()

    grad = feat.grad

    if grad is None:
        print("[GradCAM] Gradient is None")
        return None

    weights = grad.mean(dim=(2, 3), keepdim=True)

    cam = F.relu((weights * feat).sum(dim=1))

    cam = cam.squeeze().detach().cpu().numpy().astype(np.float32)

    # Normalize
    cam_min = cam.min()
    cam_max = cam.max()

    cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

    return cam

# ─────────────────────────────────────
# Heatmap Overlay
# ─────────────────────────────────────
def overlay_heatmap(image_bytes, cam, alpha=0.45):

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    image = image.resize((IMG_SIZE, IMG_SIZE))

    image_np = np.array(image).astype(np.float32)

    cam_resized = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))

    heatmap = cv2.applyColorMap(
        np.uint8(255 * cam_resized),
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    ).astype(np.float32)

    overlay = np.clip(
        alpha * heatmap + (1 - alpha) * image_np,
        0,
        255
    ).astype(np.uint8)

    output = Image.fromarray(overlay)

    buffer = io.BytesIO()

    output.save(buffer, format="JPEG", quality=90)

    buffer.seek(0)

    return base64.b64encode(buffer.read()).decode("utf-8")

# ─────────────────────────────────────
# Routes
# ─────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "classes": CLASS_NAMES,
        "input_size": IMG_SIZE
    })

@app.route("/predict", methods=["POST"])
def predict():

    if model is None:
        return jsonify({
            "error": "Model not loaded"
        }), 503

    if "image" not in request.files:
        return jsonify({
            "error": "No image uploaded"
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "error": "Empty filename"
        }), 400

    try:

        image_bytes = file.read()

        tensor = preprocess_image(image_bytes)

        # INFERENCE
        with torch.no_grad():

            logits = model(tensor)

            probs = torch.softmax(logits, dim=1)[0]

            probs = probs.detach().cpu().numpy().tolist()

        print("Probabilities:", probs)

        top_idx = int(np.argmax(probs))

        # SAFE CLASS NAME
        if top_idx >= len(CLASS_NAMES):
            prediction_name = f"Class {top_idx}"
        else:
            prediction_name = CLASS_NAMES[top_idx]

        # ─────────────────────────────
        # GradCAM
        # ─────────────────────────────
        gradcam_b64 = None

        try:

            with torch.enable_grad():

                cam = generate_gradcam(tensor, top_idx)

            if cam is not None:

                gradcam_b64 = overlay_heatmap(
                    image_bytes,
                    cam
                )

        except Exception as cam_error:

            print(f"[GradCAM] Warning – skipped: {cam_error}")

        # ─────────────────────────────
        # Probability Dictionary
        # ─────────────────────────────
        prob_dict = {}

        for i in range(min(len(CLASS_NAMES), len(probs))):

            prob_dict[CLASS_NAMES[i]] = round(
                probs[i] * 100,
                2
            )

        result = {
            "prediction": prediction_name,
            "class_index": top_idx,
            "confidence": round(probs[top_idx] * 100, 2),
            "probabilities": prob_dict,
            "gradcam": gradcam_b64
        }

        return jsonify(result)

    except Exception as e:

        print(f"[PneumoVision] Prediction error: {e}")

        traceback.print_exc()

        return jsonify({
            "error": str(e)
        }), 500

# ─────────────────────────────────────
# Main
# ─────────────────────────────────────
if __name__ == "__main__":

    ok = load_model()

    if not ok:
        print("[PneumoVision] WARNING: model failed to load")

    print(f"\n[PneumoVision] ▶ Server: http://localhost:{PORT}")
    print(f"[PneumoVision] ▶ Device: {device}")

    app.run(
        host=HOST,
        port=PORT,
        debug=False
    )
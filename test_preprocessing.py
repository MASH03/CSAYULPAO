"""
Test different preprocessing approaches to find the correct one for this model.
A correct model should:
  - Predict "No Disease" (or similar) for NORMAL X-rays
  - Predict "Bacterial" for BACTERIAL X-rays
  - Predict "Non-Xray" for grayscale non-xray images
"""
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn as nn
from PIL import Image
import os

MODEL_PATH = r"C:\Users\yulve\Desktop\pneumonia_model_download (1)\pneumonia_model_weights.pth"
NUM_CLASSES = 4

TEST_IMAGES = {
    "NORMAL X-RAY"     : r"C:\Users\yulve\Downloads\lungxraydataset\chest_xray\chest_xray\test\NORMAL\IM-0001-0001.jpeg",
    "BACTERIAL X-RAY"  : r"C:\Users\yulve\Downloads\lungxraydataset\chest_xray\chest_xray\test\PNEUMONIA\person100_bacteria_475.jpeg",
    "NON-XRAY GRAY IMG": r"C:\Users\yulve\Downloads\greyscale pic\gray\1568.jpg",
}

PREPROCESSING_MODES = {
    "A: ToTensor only (/ 255, no normalize)": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ]),
    "B: ImageNet normalize (current server)": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]),
    "C: Grayscale repeat 3ch + ToTensor": transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ]),
    "D: Grayscale + ImageNet normalize": transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]),
}

def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, NUM_CLASSES))
    state_dict = torch.load(MODEL_PATH, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()
    return model

def run(model, img_path, preprocess):
    img    = Image.open(img_path).convert("RGB")
    tensor = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].tolist()
    top_i = probs.index(max(probs))
    return top_i, [round(p * 100, 1) for p in probs]

def main():
    print(f"Loading model from {MODEL_PATH}...")
    model = load_model()
    print("Model loaded.\n")

    for mode_name, preprocess in PREPROCESSING_MODES.items():
        print(f"\n{'='*60}")
        print(f"Preprocessing: {mode_name}")
        print(f"{'='*60}")
        for img_name, img_path in TEST_IMAGES.items():
            if not os.path.exists(img_path):
                print(f"  {img_name}: FILE NOT FOUND")
                continue
            top_i, probs = run(model, img_path, preprocess)
            print(f"  {img_name:22s} -> Top class: {top_i}  |  probs: {probs}")

if __name__ == "__main__":
    main()

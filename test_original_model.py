import torch
import torchvision.transforms as transforms
from PIL import Image
import os

MODEL_PATH = r"C:\Users\yulve\Desktop\pneumonia_model_full.pth"

TEST_IMAGES = {
    "NORMAL X-RAY"     : r"C:\Users\yulve\Downloads\lungxraydataset\chest_xray\chest_xray\test\NORMAL\IM-0001-0001.jpeg",
    "BACTERIAL X-RAY"  : r"C:\Users\yulve\Downloads\lungxraydataset\chest_xray\chest_xray\test\PNEUMONIA\person100_bacteria_475.jpeg",
    "NON-XRAY GRAY IMG": r"C:\Users\yulve\Downloads\greyscale pic\gray\1568.jpg",
}

def main():
    print(f"Loading original model from {MODEL_PATH}...")
    try:
        # Load full model object
        model = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
        model.eval()
        print("Model loaded successfully.\n")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Standard ImageNet preprocessing
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    for img_name, img_path in TEST_IMAGES.items():
        if not os.path.exists(img_path):
            print(f"  {img_name}: FILE NOT FOUND")
            continue
        try:
            img = Image.open(img_path).convert("RGB")
            tensor = preprocess(img).unsqueeze(0)
            with torch.no_grad():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1)[0].tolist()
            top_i = probs.index(max(probs))
            print(f"  {img_name:22s} -> Top class: {top_i}  |  probs: {[round(p * 100, 2) for p in probs]}")
        except Exception as e:
            print(f"  {img_name}: Error during inference: {e}")

if __name__ == "__main__":
    main()

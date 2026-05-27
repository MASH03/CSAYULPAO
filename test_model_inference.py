import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn as nn
from PIL import Image
import os

def load_model(model_path):
    device = torch.device("cpu")
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(512, 4)
    )
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model

def run_inference(model, img_path):
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std =[0.229, 0.224, 0.225]),
    ])
    try:
        img = Image.open(img_path).convert("RGB")
        tensor = preprocess(img).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0].tolist()
        return logits[0].tolist(), probs
    except Exception as e:
        return f"Error: {e}", None

def main():
    model_path = r"C:\Users\yulve\Desktop\pneumonia_model_download (1)\pneumonia_model_weights.pth"
    print(f"Loading ResNet18 model from: {model_path}")
    model = load_model(model_path)
    
    test_images = {
        "NORMAL X-RAY": r"C:\Users\yulve\Downloads\lungxraydataset\chest_xray\chest_xray\test\NORMAL\IM-0001-0001.jpeg",
        "BACTERIAL X-RAY": r"C:\Users\yulve\Downloads\lungxraydataset\chest_xray\chest_xray\test\PNEUMONIA\person100_bacteria_475.jpeg",
        "NON-XRAY GRAY IMAGE": r"C:\Users\yulve\Downloads\greyscale pic\gray\1568.jpg"
    }
    
    for name, img_path in test_images.items():
        print(f"\n--- Testing {name} ---")
        if not os.path.exists(img_path):
            print(f"File not found: {img_path}")
            continue
        logits, probs = run_inference(model, img_path)
        if probs is not None:
            print("Raw Logits: ", [round(l, 4) for l in logits])
            for i, p in enumerate(probs):
                print(f"  Class Index {i}: {round(p * 100, 2)}%")
        else:
            print("Error running inference:", logits)

if __name__ == "__main__":
    main()

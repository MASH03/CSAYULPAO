import torch
import torchvision.models as models
import torch.nn as nn

try:
    model_path = r"C:\Users\yulve\Desktop\pneumonia_model_download (1)\pneumonia_model_weights.pth"
    state_dict = torch.load(model_path, map_location='cpu')

    model = models.resnet18(weights=None)
    
    # Try out the fc modification
    # We saw fc.1.weight, which implies nn.Sequential with Linear at index 1
    # Check the shape of fc.1.weight in the state_dict to know num_classes
    num_classes = state_dict['fc.1.weight'].shape[0]
    in_features = state_dict['fc.1.weight'].shape[1]
    print(f"Detected Linear layer with in_features={in_features}, out_features={num_classes}")

    model.fc = nn.Sequential(
        nn.Dropout(0.5), # This doesn't have weights, so it could be anything, index 0
        nn.Linear(in_features, num_classes)
    )

    model.load_state_dict(state_dict)
    print("SUCCESS! Loaded ResNet18 state_dict.")

except Exception as e:
    print(f"FAILED: {e}")

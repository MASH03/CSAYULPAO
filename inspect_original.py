import torch
import torchvision.models as models
import torch.nn as nn

def inspect_model(path):
    print(f"Loading: {path}")
    try:
        data = torch.load(path, map_location='cpu', weights_only=False)
        print(f"  Type: {type(data)}")
        if isinstance(data, dict):
            keys = list(data.keys())
            print(f"  Top-level keys: {keys[:5]}...")
            # Check if it's a state_dict or a checkpoint with nested state_dict
            if 'state_dict' in data:
                sd = data['state_dict']
            else:
                sd = data
            # Get the final FC/classifier layer to determine num_classes
            last_key = [k for k in sd.keys() if 'weight' in k][-1]
            print(f"  Last weight key: {last_key}")
            print(f"  Last weight shape: {tuple(sd[last_key].shape)}")
            print(f"  -> Num classes (output dim): {sd[last_key].shape[0]}")
            # Guess architecture from first conv key
            first_keys = list(sd.keys())[:3]
            print(f"  First keys: {first_keys}")
        else:
            print(f"  Loaded as full model object")
            if hasattr(data, 'state_dict'):
                sd = data.state_dict()
                last_key = [k for k in sd.keys() if 'weight' in k][-1]
                print(f"  Last weight key: {last_key}, shape: {tuple(sd[last_key].shape)}")
    except Exception as e:
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    inspect_model(r"C:\Users\yulve\Desktop\pneumonia_model_full.pth")

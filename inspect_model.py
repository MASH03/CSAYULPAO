# pyrefly: ignore [missing-import]
import torch
import sys

def main():
    model_path = r"C:\Users\yulve\Desktop\pneumonia_model_download (1)\pneumonia_model_weights.pth"
    print(f"Attempting to load model from {model_path}...")
    try:
        # Load the model on CPU
        data = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
        print("Model successfully loaded!")
        print("Type of loaded object:", type(data))
        
        if isinstance(data, dict):
            print("\nLoaded object is a dictionary (likely state_dict or training checkpoint).")
            print("Keys in dictionary:", list(data.keys()))
            if 'state_dict' in data:
                state_dict = data['state_dict']
                print("Found 'state_dict' key.")
            else:
                state_dict = data
            
            print("\nFirst 15 keys of state_dict:")
            for k in list(state_dict.keys())[:15]:
                print(f"  {k}: shape {tuple(state_dict[k].shape)}")
            print(f"Total layers/parameters in state_dict: {len(state_dict)}")
        else:
            print("\nLoaded object is a direct model instance.")
            print(data)
            
            # Check if we can get details
            if hasattr(data, 'state_dict'):
                print(f"Total layers/parameters in model's state_dict: {len(data.state_dict())}")
            
    except Exception as e:
        print("\nAn error occurred while loading the model:")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

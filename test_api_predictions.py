import requests
import os

API_URL = "http://localhost:5050/predict"

TEST_IMAGES = {
    "NORMAL X-RAY"     : r"C:\Users\yulve\Downloads\lungxraydataset\chest_xray\chest_xray\test\NORMAL\IM-0001-0001.jpeg",
    "BACTERIAL X-RAY"  : r"C:\Users\yulve\Downloads\lungxraydataset\chest_xray\chest_xray\test\PNEUMONIA\person100_bacteria_475.jpeg",
    "NON-XRAY GRAY IMG": r"C:\Users\yulve\Downloads\greyscale pic\gray\1568.jpg",
}

def main():
    print(f"Testing endpoint: {API_URL}\n")
    
    for name, path in TEST_IMAGES.items():
        if not os.path.exists(path):
            print(f"  {name}: FILE NOT FOUND ({path})")
            continue
            
        try:
            with open(path, "rb") as f:
                response = requests.post(API_URL, files={"image": f})
                
            if response.status_code == 200:
                data = response.json()
                print(f"  {name:22s} -> Predicted: {data['prediction']} | Confidence: {data['confidence']}%")
                print(f"    Probabilities: {data['probabilities']}")
            else:
                print(f"  {name:22s} -> Failed with status code: {response.status_code}")
                print(f"    Error: {response.text}")
        except Exception as e:
            print(f"  {name:22s} -> Error: {e}")

if __name__ == "__main__":
    main()

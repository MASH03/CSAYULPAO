import os

def find_xray_images():
    paths = [
        r"C:\Users\yulve\Desktop",
        r"C:\Users\yulve\Downloads",
        r"C:\Users\yulve\Documents"
    ]
    print("Searching for images with keywords...")
    keywords = ["xray", "x-ray", "chest", "pneumonia", "normal", "bacterial", "viral", "person"]
    found = []
    for base in paths:
        if not os.path.exists(base):
            continue
        for root, dirs, files in os.walk(base):
            if any(p in root for p in ["node_modules", ".git", ".next", "AppData", "Local"]):
                continue
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    path = os.path.join(root, f)
                    if any(k in path.lower() for k in keywords):
                        print(f"Found keyword image: {path}")
                        found.append(path)
                        if len(found) >= 15:
                            return found
    return found

if __name__ == "__main__":
    find_xray_images()

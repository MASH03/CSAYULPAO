import os

def search_downloads():
    path = r"C:\Users\yulve\Downloads"
    if not os.path.exists(path):
        print("Downloads path does not exist.")
        return
        
    print(f"Scanning {path}...")
    keywords = ["gray", "non-xray", "non_xray", "nonxray", "pneumonia", "dataset"]
    for root, dirs, files in os.walk(path):
        # Skip deep nesting to be fast
        if any(p in root for p in ["node_modules", ".git", "AppData", "Local"]):
            continue
        for d in dirs:
            if any(k in d.lower() for k in keywords):
                dir_path = os.path.join(root, d)
                print(f"Found folder: {dir_path}")
                try:
                    contents = os.listdir(dir_path)
                    print(f"  Contents: {contents[:10]}")
                except Exception as e:
                    print(f"  Error: {e}")

if __name__ == "__main__":
    search_downloads()

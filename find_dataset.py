import os

def find_all_scripts():
    paths_to_search = [
        r"C:\Users\yulve\Downloads"
    ]
    
    print("Searching for scripts and notebooks...")
    for base in paths_to_search:
        if not os.path.exists(base):
            continue
        for root, dirs, files in os.walk(base):
            if any(p in root for p in ["node_modules", ".git", ".next", "AppData", "Local"]):
                continue
            for f in files:
                if f.endswith(('.py', '.ipynb')):
                    file_path = os.path.join(root, f)
                    print(f"Found script: {file_path}")

if __name__ == "__main__":
    find_all_scripts()

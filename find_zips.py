import os

def find_zips():
    paths = [
        r"C:\Users\yulve\Desktop",
        r"C:\Users\yulve\Downloads"
    ]
    print("Searching for archive files...")
    extensions = ('.zip', '.rar', '.tar.gz', '.7z', '.tgz')
    for base in paths:
        if not os.path.exists(base):
            continue
        for root, dirs, files in os.walk(base):
            if any(p in root for p in ["node_modules", ".git", ".next", "AppData", "Local"]):
                continue
            for f in files:
                if f.lower().endswith(extensions):
                    print(f"Found archive: {os.path.join(root, f)}")

if __name__ == "__main__":
    find_zips()

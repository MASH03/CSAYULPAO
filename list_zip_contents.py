import zipfile
import os

def list_zip(zip_path):
    if not os.path.exists(zip_path):
        print(f"Zip path does not exist: {zip_path}")
        return
    print(f"\n--- Listing contents of {os.path.basename(zip_path)} ---")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            for info in zf.infolist():
                print(f"  {info.filename} (Size: {info.file_size} bytes)")
    except Exception as e:
        print(f"  Error reading zip: {e}")

def main():
    zips = [
        r"C:\Users\yulve\Downloads\pneumonia_model_download (1).zip",
        r"C:\Users\yulve\Downloads\pneumonia_model_download.zip"
    ]
    for z in zips:
        list_zip(z)

if __name__ == "__main__":
    main()

import os

def find_classes():
    path = r"C:\Users\yulve\Downloads\lungxraydataset"
    if os.path.exists(path):
        print(f"Listing subdirectories in {path}:")
        for root, dirs, files in os.walk(path):
            # Print directories that are subfolders of 'train' or 'test' or 'val'
            if os.path.basename(root).lower() in ["train", "test", "val"]:
                print(f"Found dataset split: {root}")
                print(f"Classes: {dirs}")
                # Print path of classes
                for d in dirs:
                    class_dir = os.path.join(root, d)
                    print(f"  Class '{d}' contains {len(os.listdir(class_dir))} files.")
                break
    else:
        print("Path does not exist.")

if __name__ == "__main__":
    find_classes()

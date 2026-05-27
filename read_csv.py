import pandas as pd
import os

def check_csv():
    csv_path = r"C:\Users\yulve\Downloads\pneumonia_dataset\labels_train.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print("CSV columns:", df.columns)
        print("Shape:", df.shape)
        print("Head:")
        print(df.head(10))
        if 'class_id' in df.columns:
            print("\nUnique class_id values:")
            print(df['class_id'].value_counts())
        if 'label' in df.columns:
            print("\nUnique label values:")
            print(df['label'].value_counts())
            # Print mapping of class_id to label
            mapping = df.groupby(['class_id', 'label']).size()
            print("\nMapping of class_id to label:")
            print(mapping)
    else:
        print("CSV path does not exist.")

if __name__ == "__main__":
    check_csv()

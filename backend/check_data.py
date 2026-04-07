import kagglehub
import os

def check_dataset():
    print("Checking Kaggle dataset...")
    try:
        path = kagglehub.dataset_download("nuezzz/chess-dataset")
        print(f"Dataset found at: {path}")
        files = os.listdir(path)
        print(f"Files in dataset: {files}")
        return path
    except Exception as e:
        print(f"Error checking dataset: {e}")
        return None

if __name__ == "__main__":
    check_dataset()

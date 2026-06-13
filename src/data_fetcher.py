import pandas as pd
import os
import urllib.request

def fetch_kaggle_dataset():
    print("Fetching UpdatedResumeDataSet.csv from public GitHub mirror...")
    
    # Valid working URL for the Kaggle dataset
    url = "https://raw.githubusercontent.com/611noorsaeed/Resume-Screening-App/main/UpdatedResumeDataSet.csv"
    
    os.makedirs("data", exist_ok=True)
    save_path = "data/UpdatedResumeDataSet.csv"
    
    try:
        urllib.request.urlretrieve(url, save_path)
        print(f"Dataset successfully downloaded to {save_path}")
        
        # Verify
        df = pd.read_csv(save_path)
        print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns.")
        print("Categories found:", df['Category'].nunique())
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")

if __name__ == "__main__":
    fetch_kaggle_dataset()

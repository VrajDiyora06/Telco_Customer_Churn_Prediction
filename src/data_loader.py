import pandas as pd
import os

def load_data(filepath):
    """
    Load data from a CSV file.
    
    Args:
        filepath (str): Path to the CSV file.
        
    Returns:
        pd.DataFrame: Loaded DataFrame.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found at {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"Data loaded successfully from {filepath}. Shape: {df.shape}")
    return df

if __name__ == "__main__":
    # Test loading
    try:
        df = load_data("../data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
        print(df.head())
    except Exception as e:
        print(e)

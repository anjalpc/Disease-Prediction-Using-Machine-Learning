import pandas as pd
from config import DATA_PATH

def load_data():
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset loaded: {df.shape}")
    print(df.head())
    return df

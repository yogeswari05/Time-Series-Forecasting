# prep_stars.py
import pandas as pd
import numpy as np

def load_and_clean(path="cleaned_data.csv"):
    df = pd.read_csv(path)

    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Sort by time for each repo
    df = df.sort_values(["repository_id", "timestamp"])

    # Forward-fill missing star jumps (GitHub stars are monotonic)
    df['stars'] = df.groupby("repository_id")['stars'].ffill()

    # Remove duplicates
    df = df.drop_duplicates()

    return df

def make_incremental(df):
    df["delta"] = df.groupby("repository_id")["stars"].diff().fillna(0)
    return df

def scale_series(df, mode="cumulative"):
    """ Min-Max scaling per repository (0-1) """
    col = "stars" if mode == "cumulative" else "delta"
    df[f"{col}_scaled"] = df.groupby("repository_id")[col].transform(
        lambda x: (x - x.min()) / (x.max() - x.min() + 1e-9)
    )
    return df

def prepare_dataset(path="cleaned_data.csv", mode="cumulative"):
    df = load_and_clean(path)
    df = make_incremental(df)
    df = scale_series(df, mode=mode)
    return df

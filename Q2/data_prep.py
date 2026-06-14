import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def load_data(path):
    df = pd.read_csv(path)

    # If the column is named x_value
    if "x_value" in df.columns:
        data = df["x_value"].values
    else:
        data = df.iloc[:, 0].values  # fallback for unnamed column

    return data.reshape(-1, 1)

def create_splits(data, train_ratio=0.7, val_ratio=0.15):
    n = len(data)
    train_end = int(train_ratio * n)
    val_end = int((train_ratio + val_ratio) * n)
    
    train = data[:train_end]
    val = data[train_end:val_end]
    test = data[val_end:]

    print(f"Train={len(train)}, Val={len(val)}, Test={len(test)}")
    return train, val, test

def normalize(train, val, test):
    scaler = MinMaxScaler()
    train_s = scaler.fit_transform(train)
    val_s = scaler.transform(val)
    test_s = scaler.transform(test)
    return train_s, val_s, test_s, scaler

def create_supervised_pairs(data, p):
    X, y = [], []
    for i in range(p, len(data)):
        X.append(data[i-p:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

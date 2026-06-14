# train_models.py
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class SeqDataset(Dataset):
    def __init__(self, series, window=10):
        self.series = series
        self.window = window

    def __len__(self):
        return len(self.series) - self.window

    def __getitem__(self, idx):
        x = self.series[idx:idx+self.window]
        y = self.series[idx+self.window]
        return torch.tensor(x).float(), torch.tensor([y]).float()

def get_loader(series, window=10, batch=16):
    dataset = SeqDataset(series, window)
    loader = DataLoader(dataset, batch_size=batch, shuffle=True)
    return loader

def train_model(model, loader, lr=1e-3, epochs=20):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    for e in range(epochs):
        for x, y in loader:
            x = x.unsqueeze(-1)  # [B, W, 1]
            pred = model(x)
            loss = loss_fn(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()

    return model

def predict_autoregressive(model, series, window=10, steps=20):
    model.eval()
    hist = list(series[-window:])
    preds = []

    for _ in range(steps):
        x = torch.tensor(hist[-window:]).float().unsqueeze(0).unsqueeze(-1)
        pred = model(x).item()
        preds.append(pred)
        hist.append(pred)

    return preds

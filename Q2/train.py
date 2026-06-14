# train.py FIXED
import torch
import torch.nn as nn
import torch.optim as optim

def train_model(model, train_X, train_y, val_X, val_y, epochs=100, lr=1e-3, rnn=False):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()

        X = torch.tensor(train_X, dtype=torch.float32)
        y = torch.tensor(train_y, dtype=torch.float32)

        if rnn:   # Only RNN requires 3D input
            X = X.unsqueeze(-1)     # (batch, p, 1)

        preds = model(X)
        loss = criterion(preds.squeeze(), y.squeeze())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # -------- Validation --------
        model.eval()
        with torch.no_grad():
            Xv = torch.tensor(val_X, dtype=torch.float32)
            yv = torch.tensor(val_y, dtype=torch.float32)

            if rnn:
                Xv = Xv.unsqueeze(-1)

            val_preds = model(Xv)
            val_loss = criterion(val_preds.squeeze(), yv.squeeze())

        train_losses.append(loss.item())
        val_losses.append(val_loss.item())

        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}: Train={loss.item():.4f}, Val={val_loss.item():.4f}")

    # Return validation metrics
    mae = torch.mean(torch.abs(val_preds.squeeze() - yv.squeeze())).item()
    mse = val_loss.item()

    return model, mae, mse, train_losses, val_losses

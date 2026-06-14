import matplotlib.pyplot as plt
import numpy as np
import os
import torch
from sklearn.metrics import mean_absolute_error

def save_plot(fig, filename):
    os.makedirs("plots", exist_ok=True)
    fig.savefig(f"plots/{filename}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: plots/{filename}")

def plot_losses(train_losses, val_losses):
    fig = plt.figure()
    plt.plot(train_losses, label="Train")
    plt.plot(val_losses, label="Validation")
    plt.legend()
    plt.title("Training vs Validation Loss")
    save_plot(fig, "loss_curve.png")

def plot_predictions(true_y, pred_y, title="Test Predictions"):
    fig = plt.figure()
    plt.plot(true_y, label="True")
    plt.plot(pred_y, label="Predicted", alpha=0.7)
    plt.legend()
    plt.title(title)
    save_plot(fig, "test_predictions.png")

def error_vs_forecast_length(model, series, p, max_horizon=20):
    model.eval()
    errors = []

    for h in range(1, max_horizon + 1):
        preds = []
        seq = series[:p].flatten().tolist()

        for step in range(h):
            x = torch.tensor(seq[-p:], dtype=torch.float32).view(1, p, 1)
            with torch.no_grad():
                next_val = model(x).item()
            seq.append(next_val)
            preds.append(next_val)

        true_vals = series[p:p+h].flatten()
        preds = np.array(preds[:len(true_vals)])

        errors.append(mean_absolute_error(true_vals, preds))

    fig = plt.figure()
    plt.plot(range(1, max_horizon+1), errors, marker="o")
    plt.xlabel("Forecast Horizon")
    plt.ylabel("MAE")
    plt.title("Forecast Error vs Horizon")
    save_plot(fig, "forecast_error_vs_horizon.png")

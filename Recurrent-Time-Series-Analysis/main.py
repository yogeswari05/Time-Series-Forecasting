# main.py
import os
import csv
import json
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

from data_prep import load_data, create_splits, normalize, create_supervised_pairs
from train import train_model
from identify import identify_recurrence_rnn
from analyze import save_plot, plot_predictions, plot_losses  # note: save_plot used inside analyze functions
from model import LinearAR, MLP, SimpleRNN
import pandas as pd

# ----------------- Helpers -----------------
def parameter_count(model):
    return sum(p.numel() for p in model.parameters())

def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)

def load_model_state(model, path, device='cpu'):
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model

def evaluate_single_step(model, X, y, rnn=False):
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X, dtype=torch.float32)
        if rnn:
            X_t = X_t.unsqueeze(-1)
        # preds = model(X_t).cpu().numpy().flatten()
        preds = model(X_t)
    mae = mean_absolute_error(y, preds)
    mse = mean_squared_error(y, preds)
    return mae, mse, preds

def autoregressive_forecast_model(model, init_seq, steps, p, rnn=False):
    """
    init_seq: numpy array (series) used as initial values; we'll use its last p values
    returns: array of length steps (predictions)
    """
    model.eval()
    seq = list(init_seq.flatten())
    preds = []
    with torch.no_grad():
        for _ in range(steps):
            x = np.array(seq[-p:]).reshape(1, p)  # (1,p)
            x_t = torch.tensor(x, dtype=torch.float32)
            if rnn:
                x_t = x_t.unsqueeze(-1)  # (1,p,1)
            out = model(x_t).cpu().numpy().flatten()[0]
            preds.append(out)
            seq.append(out)
    return np.array(preds)

def autoregressive_forecast_analytic(reg, poly, init_seq, steps, p):
    seq = list(init_seq.flatten())
    preds = []
    for _ in range(steps):
        x = np.array(seq[-p:]).reshape(1, -1)
        x_poly = poly.transform(x)
        out = reg.predict(x_poly).flatten()[0]
        preds.append(out)
        seq.append(out)
    return np.array(preds)

# Compute forecast errors for horizons for both models and analytic F
def forecast_errors_vs_horizon(model, reg, poly, series, p, max_horizon=20, rnn=False):
    horizons = list(range(1, max_horizon+1))
    errors_model = []
    errors_analytic = []
    # for stability, we will start forecast from the beginning of test (index p) and average errors across many starting points
    for h in horizons:
        model_errs = []
        analytic_errs = []
        # average across multiple starting points in the series to get robust error estimates
        # avoid going out of bounds: need index + p + h <= len(series)
        for start in range(0, len(series) - (p + h) + 1, max(1, (len(series) - (p + h)) // 50 + 1)):
            init_seq = series[start:start+p]  # shape (p,1)
            true_vals = series[start+p:start+p+h].flatten()
            # model forecast
            mdl_preds = autoregressive_forecast_model(model, init_seq, h, p, rnn=rnn)
            mdl_preds = mdl_preds[:len(true_vals)]
            # analytic forecast
            an_preds = autoregressive_forecast_analytic(reg, poly, init_seq, h, p)
            an_preds = an_preds[:len(true_vals)]
            # compute MAE
            if len(true_vals) == 0:
                continue
            model_errs.append(mean_absolute_error(true_vals, mdl_preds))
            analytic_errs.append(mean_absolute_error(true_vals, an_preds))
        # average
        errors_model.append(np.mean(model_errs) if model_errs else np.nan)
        errors_analytic.append(np.mean(analytic_errs) if analytic_errs else np.nan)
    return horizons, errors_model, errors_analytic

# ----------------- Main experiment -----------------
def run_experiments():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    # Load data (file name)
    data_file = "recurrence_timeseries.csv"
    series = load_data(data_file)  # shape (T,1)

    # Splits and normalization
    train, val, test = create_splits(series)
    train_s, val_s, test_s, scaler = normalize(train, val, test)

    # Prepare supervised pairs for multiple p; but we'll create pairs inside loop
    model_types = ["LinearAR", "MLP", "RNN"]
    p_list = [3, 5, 10]              # tune or expand as you like
    hidden_list = [16, 32]           # for MLP and RNN
    epochs = 80
    lr = 1e-3

    # results table header
    results_csv = "results/hyperparams_results.csv"
    with open(results_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model_type", "p", "hidden", "params", "val_MAE", "val_MSE", "train_epochs", "model_path"])

    # Keep a small summary dict to later pick best models
    results = []

    for model_type in model_types:
        for p in p_list:
            # create supervised pairs for train/val/test
            train_X, train_y = create_supervised_pairs(train_s, p)
            val_X, val_y = create_supervised_pairs(val_s, p)
            test_X, test_y = create_supervised_pairs(test_s, p)

            if model_type == "LinearAR":
                hidden_choices = [None]
            else:
                hidden_choices = hidden_list

            for hidden in hidden_choices:
                if model_type == "LinearAR":
                    model = LinearAR(p)
                elif model_type == "MLP":
                    model = MLP(p, hidden=hidden)
                else:
                    model = SimpleRNN(input_size=1, hidden_size=hidden, num_layers=1)

                # Train
                rnn_flag = (model_type == "RNN")
                trained_model, val_mae, val_mse, train_losses, val_losses = train_model(
                    model, train_X, train_y, val_X, val_y,
                    epochs=epochs, lr=lr, rnn=rnn_flag
                )

                # save model
                model_name = f"{model_type}_p{p}"
                if hidden is not None:
                    model_name += f"_h{hidden}"
                model_path = f"models/{model_name}.pt"
                save_model(trained_model, model_path)

                # count params
                params = parameter_count(trained_model)

                # write to csv
                with open(results_csv, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([model_type, p, hidden if hidden is not None else "", params, f"{val_mae:.6f}", f"{val_mse:.6f}", epochs, model_path])

                # store in results list
                results.append({
                    "model_type": model_type,
                    "p": p,
                    "hidden": hidden,
                    "params": params,
                    "val_mae": val_mae,
                    "val_mse": val_mse,
                    "model_path": model_path,
                    "train_losses": train_losses,
                    "val_losses": val_losses,
                    "train_X_shape": train_X.shape
                })

                # Save training/validation loss plot for this run
                fig = plot_losses(train_losses, val_losses)  # note: your analyze.plot_losses currently saves; ensure it returns fig or prints path. If not, call save_plot directly here.
                # The analyze.plot_losses we provided earlier saves as loss_curve.png globally; to avoid overwriting, let's save a copy:
                # create a specific loss file
                plt.figure()
                plt.plot(train_losses, label="Train")
                plt.plot(val_losses, label="Val")
                plt.title(f"Loss: {model_name}")
                plt.legend()
                plt.savefig(f"plots/loss_{model_name}.png", dpi=200, bbox_inches="tight")
                plt.close()

    # ---- Post-process: pick best RNN and best analytic from RNN ----
    # load results CSV to find best models by val_MSE
    df = pd.read_csv(results_csv)
    # sort by val_MSE
    df_sorted = df.sort_values(by="val_MSE")
    df_sorted.to_csv("results/hyperparams_results_sorted.csv", index=False)

    # pick top 1 RNN and top 1 LinearAR (for parsimony comparison)
    best_rnn_row = df_sorted[df_sorted["model_type"] == "RNN"].head(1)
    best_linear_row = df_sorted[df_sorted["model_type"] == "LinearAR"].head(1)

    summary_lines = []
    summary_lines.append("Experiment summary\n")
    summary_lines.append(df_sorted.head(10).to_string())
    # Save a text summary
    with open("report_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    # If we found a RNN, identify analytical recurrence from its val mapping
    if not best_rnn_row.empty:
        row = best_rnn_row.iloc[0]
        model_path = row["model_path"]
        p_best = int(row["p"])
        hidden_best = int(row["model_path"].split("_h")[-1].split(".pt")[0]) if "_h" in row["model_path"] else 32

        # create a new RNN instance and load weights
        rnn_model = SimpleRNN(input_size=1, hidden_size=hidden_best, num_layers=1)
        load_model_state(rnn_model, model_path)

        # Prepare val pairs for degree-3 polynomial fit (identify recurrence)
        val_X_all, val_y_all = create_supervised_pairs(val_s, p_best)
        reg, poly = identify_recurrence_rnn(rnn_model, val_X_all, val_y_all, degree=3)

        # Evaluate single-step on test for RNN and analytic
        test_X_all, test_y_all = create_supervised_pairs(test_s, p_best)
        mae_rnn, mse_rnn, preds_rnn = evaluate_single_step(rnn_model, test_X_all, test_y_all, rnn=True)
        # analytic single-step
        X_poly = poly.transform(test_X_all)
        preds_analytic = reg.predict(X_poly)
        mae_analytic = mean_absolute_error(test_y_all, preds_analytic)
        mse_analytic = mean_squared_error(test_y_all, preds_analytic)

        # Save single-step comparison plot
        plt.figure(figsize=(8,4))
        plt.plot(test_y_all, label="True")
        plt.plot(preds_rnn, label="RNN")
        plt.plot(preds_analytic, label="Analytic", linestyle="--")
        plt.legend()
        plt.title("Single-step: RNN vs Analytic")
        plt.savefig("plots/single_step_rnn_vs_analytic.png", dpi=200, bbox_inches="tight")
        plt.close()

        # Forecast error vs horizon (average MAE)
        horizons, err_model, err_analytic = forecast_errors_vs_horizon(rnn_model, reg, poly, test_s, p_best, max_horizon=30, rnn=True)
        plt.figure()
        plt.plot(horizons, err_model, marker='o', label="RNN AR")
        plt.plot(horizons, err_analytic, marker='x', label="Analytic AR")
        plt.xlabel("Horizon")
        plt.ylabel("MAE")
        plt.legend()
        plt.title("Forecast Error vs Horizon (RNN vs Analytic)")
        plt.savefig("plots/forecast_error_rnn_vs_analytic.png", dpi=200, bbox_inches="tight")
        plt.close()

        # Save parameter vs performance scatter (complexity-accuracy)
        df_plot = df_sorted.copy()
        plt.figure()
        plt.scatter(df_plot["params"], df_plot["val_MSE"])
        for i, r in df_plot.head(10).iterrows():
            plt.annotate(f"{r['model_type']}_p{int(r['p'])}", (r['params'], r['val_MSE']))
        plt.xscale('log')
        plt.yscale('log')
        plt.xlabel("Parameter count (log)")
        plt.ylabel("Validation MSE (log)")
        plt.title("Complexity vs Validation MSE")
        plt.savefig("plots/complexity_vs_mse.png", dpi=200, bbox_inches="tight")
        plt.close()

        # Long-horizon stability example: forecast 200 steps and save series plot
        long_h = 200
        init_seq = test_s[:p_best]
        rnn_long = autoregressive_forecast_model(rnn_model, init_seq, long_h, p_best, rnn=True)
        analytic_long = autoregressive_forecast_analytic(reg, poly, init_seq, long_h, p_best)
        # Build a single plot showing initial true sequence and long forecasts
        plt.figure(figsize=(10,4))

        # x-axis for true initial values
        x_true = np.arange(0, p_best)

        # x-axis for forecasted values
        x_fore = np.arange(p_best, p_best + long_h)

        plt.plot(x_true, test_s[:p_best].flatten(), label="Initial true sequence")
        plt.plot(x_fore, rnn_long, label="RNN long forecast")
        plt.plot(x_fore, analytic_long, label="Analytic long forecast", linestyle="--")

        plt.xlabel("Time step")
        plt.ylabel("Value")
        plt.title("Long-horizon Stability Test")
        plt.legend()

        plt.savefig("plots/long_horizon_forecast.png", dpi=200, bbox_inches="tight")
        plt.close()

        # Write a short textual summary
        summary_text = []
        summary_text.append("BEST RNN configuration (from sweep):\n")
        summary_text.append(row.to_string())
        summary_text.append("\nSingle-step test results:\n")
        summary_text.append(f"RNN single-step MAE={mae_rnn:.6f}, MSE={mse_rnn:.6f}")
        summary_text.append(f"Analytic single-step MAE={mae_analytic:.6f}, MSE={mse_analytic:.6f}")
        summary_text.append("\nPlots saved to plots/*.png")
        with open("report_summary.txt", "a", encoding="utf-8") as f:
            f.write("\n".join(summary_text))

    print("All experiments finished. Results saved in results/, plots/, models/, and report_summary.txt")

if __name__ == "__main__":
    run_experiments()

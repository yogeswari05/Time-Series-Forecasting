# evaluate.py
import numpy as np
import matplotlib.pyplot as plt
import os

def mae(y, yhat):
    return np.mean(np.abs(y - yhat))

def rmse(y, yhat):
    return np.sqrt(np.mean((y - yhat)**2))

def evaluate_model(test, preds):
    return mae(test, preds), rmse(test, preds)



# ============================================================
#   MULTI-STEP HORIZON EVALUATION
# ============================================================
def evaluate_horizons(model_name, repo_name, test, full_preds, horizons):
    """
    full_preds: full autoregressive predictions for entire test window
    horizons: list of horizon lengths [1,3,7,14]
    """
    results = {}
    N = len(test)

    for h in horizons:
        if h > N:
            continue

        pred_h = full_preds[h - 1]      # zero-indexed
        true_h = test[h - 1]

        mae_h = abs(true_h - pred_h)
        rmse_h = np.sqrt((true_h - pred_h)**2)

        results[h] = {"mae": mae_h, "rmse": rmse_h}

    return results



# ============================================================
#   HORIZON ERROR PLOT
# ============================================================
def plot_horizon_errors(repo, model, horizon_results):
    os.makedirs("plots", exist_ok=True)

    horizons = list(horizon_results.keys())
    maes = [horizon_results[h]["mae"] for h in horizons]
    rmses = [horizon_results[h]["rmse"] for h in horizons]

    plt.figure(figsize=(8,5))

    plt.plot(horizons, maes, marker='o', label="MAE")
    plt.plot(horizons, rmses, marker='o', label="RMSE")

    plt.title(f"{repo} - {model} Error vs Forecast Horizon")
    plt.xlabel("Forecast Horizon (h)")
    plt.ylabel("Prediction Error")
    plt.grid(True)
    plt.legend()

    safe_repo = repo.replace("/", "_")
    filename = f"plots/{safe_repo}_{model}_error_vs_horizon.png"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()



# ============================================================
#   FORECAST PLOT (MAIN VISUALIZATION)
# ============================================================
def plot_forecast(series, preds, title, repo_name, model_name):
    repo_clean = repo_name.replace("/", "_").replace("\\", "_")
    os.makedirs("plots", exist_ok=True)

    plt.figure(figsize=(8,5))

    t = np.arange(len(series))
    tp = np.arange(len(series), len(series) + len(preds))

    plt.plot(t, series, label="History")
    plt.plot(tp, preds, label="Forecast")

    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Scaled Stars")
    plt.grid(True)
    plt.legend()

    filename = f"plots/{repo_clean}_{model_name}.png"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

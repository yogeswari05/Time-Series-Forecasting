# main.py
import warnings
warnings.filterwarnings("ignore")   # Suppress ALL ARIMA warnings

from prep_stars import prepare_dataset
from split_repos import train_test_split_repo
from classical import fit_arma, forecast_arma
from dl_models import RNNModel, CNN1DModel
from train_models import get_loader, train_model, predict_autoregressive
from evaluate import (
    evaluate_model,
    plot_forecast,
    evaluate_horizons,
    plot_horizon_errors
)


REPOS = ["facebook/react", "pallets/flask"]
HORIZONS = [1, 3, 7, 14]


def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def format_overall(name, metrics):
    mae, rmse = metrics
    return f"{name:<6} |  MAE: {mae:0.6f}   RMSE: {rmse:0.6f}"


def format_horizon_table(model, horizon_results):
    print(f"\n  Horizon-wise errors for {model.upper()}:")
    print("  -------------------------------------------")
    print("   h    |     MAE        |      RMSE")
    print("  -------------------------------------------")
    for h in sorted(horizon_results.keys()):
        mae = horizon_results[h]["mae"]
        rmse = horizon_results[h]["rmse"]
        print(f"   {h:<4} |  {mae:0.8f}  |  {rmse:0.8f}")
    print("  -------------------------------------------")


def run_pipeline():
    df = prepare_dataset("cleaned_data.csv", mode="cumulative")
    final_results = {}

    for repo in REPOS:
        print_section(f"Repository: {repo}")

        train, test = train_test_split_repo(df, repo)

        repo_clean = repo.replace("/", "_")

        # -------------------------------------------------------
        # ARMA
        # -------------------------------------------------------
        arma_model = fit_arma(train)
        arma_preds = forecast_arma(arma_model, len(test))
        arma_overall = evaluate_model(test, arma_preds)
        arma_horizons = evaluate_horizons("arma", repo, test, arma_preds, HORIZONS)
        plot_forecast(train, arma_preds, f"{repo} - ARMA", repo, "arma")
        plot_horizon_errors(repo, "arma", arma_horizons)

        final_results[(repo, "arma")] = (arma_overall, arma_horizons)


        # -------------------------------------------------------
        # RNN
        # -------------------------------------------------------
        loader = get_loader(train)
        rnn = RNNModel()
        rnn = train_model(rnn, loader)
        rnn_preds = predict_autoregressive(rnn, train, window=10, steps=len(test))
        rnn_overall = evaluate_model(test, rnn_preds)
        rnn_horizons = evaluate_horizons("rnn", repo, test, rnn_preds, HORIZONS)
        plot_forecast(train, rnn_preds, f"{repo} - RNN", repo, "rnn")
        plot_horizon_errors(repo, "rnn", rnn_horizons)

        final_results[(repo, "rnn")] = (rnn_overall, rnn_horizons)


        # -------------------------------------------------------
        # CNN
        # -------------------------------------------------------
        cnn = CNN1DModel()
        cnn = train_model(cnn, loader)
        cnn_preds = predict_autoregressive(cnn, train, window=10, steps=len(test))
        cnn_overall = evaluate_model(test, cnn_preds)
        cnn_horizons = evaluate_horizons("cnn", repo, test, cnn_preds, HORIZONS)
        plot_forecast(train, cnn_preds, f"{repo} - CNN", repo, "cnn")
        plot_horizon_errors(repo, "cnn", cnn_horizons)

        final_results[(repo, "cnn")] = (cnn_overall, cnn_horizons)


        # ======================================================
        #       Pretty Print Results for This Repository
        # ======================================================
        print("\nOVERALL METRICS:")
        print("-------------------------")
        print(format_overall("ARMA", arma_overall))
        print(format_overall("RNN", rnn_overall))
        print(format_overall("CNN", cnn_overall))

        format_horizon_table("ARMA", arma_horizons)
        format_horizon_table("RNN", rnn_horizons)
        format_horizon_table("CNN", cnn_horizons)


    # ======================================================
    # Final line
    # ======================================================
    print_section("ALL RESULTS GENERATED & PLOTS SAVED IN /plots FOLDER")


if __name__ == "__main__":
    run_pipeline()

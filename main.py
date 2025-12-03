"""
Main pipeline for epidemiological modeling project.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Import all modules
from s01_download_covid_data import download_covid_data
from s02_download_oxcgrt import download_oxcgrt
from s03_download_owid_vaccinations import download_owid_vaccinations
from s04_preprocess_data import preprocess_all_data
from s05_sarima_forecasting import fit_and_forecast_sarima
from s06_statespace_models import (
    fit_unobserved_components_poisson,
    forecast_unobserved_components,
    fit_negative_binomial_glm,
    forecast_negative_binomial,
)
from s07_model_validation import compute_all_metrics, print_metrics
from s08_cusum_detection import detect_changes as cusum_detect
from s09_bocpd_detection import detect_changes_bocpd
from s11_counterfactual_forecasts import counterfactual_analysis
from s12_estimate_avoided_cases import estimate_avoided_cases
from s13_early_vaccination_sim import simulate_early_vaccination
from s14_delayed_lockdown_sim import simulate_delayed_lockdown
from s15_create_visualizations import (
    plot_forecast_comparison,
    plot_cusum,
    plot_bocpd_heatmap,
    plot_counterfactual_curve,
    plot_scenario_bar_chart,
    save_all_plots,
)


def main():
    """
    Main pipeline execution.
    """
    print("=" * 60)
    print("EPIDEMIOLOGICAL MODELING PIPELINE")
    print("=" * 60)

    # Step 1: Download all datasets if not cached
    print("\n[Step 1] Downloading datasets...")
    print("-" * 60)
    try:
        download_covid_data()
        download_oxcgrt()
        download_owid_vaccinations()
        print("✓ All datasets downloaded/cached")
    except Exception as e:
        print(f"✗ Error downloading datasets: {e}")
        return

    # Step 2: Preprocess into weekly series
    print("\n[Step 2] Preprocessing data...")
    print("-" * 60)
    try:
        merged_data = preprocess_all_data()
        print("✓ Data preprocessed")
    except Exception as e:
        print(f"✗ Error preprocessing data: {e}")
        return

    # Prepare data for modeling
    if "weekly_cases" not in merged_data.columns:
        print("✗ weekly_cases column not found in processed data")
        return

    # Remove any rows with missing cases
    merged_data = merged_data.dropna(subset=["weekly_cases"])
    merged_data = merged_data[merged_data["weekly_cases"] >= 0]

    if len(merged_data) < 50:
        print(f"✗ Insufficient data: {len(merged_data)} rows")
        return

    # Step 3: Split into train/test
    print("\n[Step 3] Splitting data into train/test...")
    print("-" * 60)
    split_idx = int(len(merged_data) * 0.8)
    train_data = merged_data.iloc[:split_idx]
    test_data = merged_data.iloc[split_idx:]

    train_cases = train_data["weekly_cases"].values
    test_cases = test_data["weekly_cases"].values
    train_dates = train_data["date"].values
    test_dates = test_data["date"].values

    print(f"Train size: {len(train_cases)}, Test size: {len(test_cases)}")

    # Step 4: Fit models
    print("\n[Step 4] Fitting models...")
    print("-" * 60)

    models = {}
    forecasts = {}

    # SARIMA
    try:
        print("Fitting SARIMA...")
        sarima_forecast, sarima_ci, sarima_model = fit_and_forecast_sarima(
            train_cases, len(test_cases), seasonal_periods=52
        )
        models["SARIMA"] = sarima_model
        forecasts["SARIMA"] = sarima_forecast
        print("✓ SARIMA fitted")
    except Exception as e:
        print(f"✗ SARIMA error: {e}")

    # State-space Poisson
    try:
        print("Fitting State-Space Poisson...")
        uc_model = fit_unobserved_components_poisson(train_cases, seasonal_periods=52)
        uc_forecast, uc_ci = forecast_unobserved_components(uc_model, len(test_cases))
        models["State-Space"] = uc_model
        forecasts["State-Space"] = uc_forecast
        print("✓ State-Space Poisson fitted")
    except Exception as e:
        print(f"✗ State-Space error: {e}")

    # Negative Binomial GLM
    try:
        print("Fitting Negative Binomial GLM...")
        nb_model = fit_negative_binomial_glm(train_cases)
        nb_forecast, nb_ci = forecast_negative_binomial(nb_model, len(test_cases))
        models["Negative Binomial"] = nb_model
        forecasts["Negative Binomial"] = nb_forecast
        print("✓ Negative Binomial GLM fitted")
    except Exception as e:
        print(f"✗ Negative Binomial error: {e}")

    # Step 5: Compute forecast metrics
    print("\n[Step 5] Computing forecast metrics...")
    print("-" * 60)
    for model_name, forecast in forecasts.items():
        if len(forecast) == len(test_cases):
            metrics = compute_all_metrics(test_cases, forecast)
            print_metrics(metrics, model_name)

    # Step 6: Change detection
    print("\n[Step 6] Performing change detection...")
    print("-" * 60)

    # CUSUM
    try:
        print("Running CUSUM detection...")
        # Use SARIMA forecast if available, otherwise use first available
        forecast_for_detection = forecasts.get("SARIMA", list(forecasts.values())[0])
        if len(forecast_for_detection) == len(test_cases):
            cusum_results = cusum_detect(
                test_cases, forecast_for_detection, threshold=3.0
            )
            print(
                f"✓ CUSUM: {len(cusum_results['change_points'])} change points detected"
            )
        else:
            cusum_results = None
            print("✗ CUSUM: Forecast length mismatch")
    except Exception as e:
        print(f"✗ CUSUM error: {e}")
        cusum_results = None

    # BOCPD
    try:
        print("Running BOCPD detection...")
        bocpd_results = detect_changes_bocpd(train_cases, hazard=250)
        print(f"✓ BOCPD: {len(bocpd_results['change_points'])} change points detected")
    except Exception as e:
        print(f"✗ BOCPD error: {e}")
        bocpd_results = None

    # Step 7: Counterfactual analysis
    print("\n[Step 7] Running counterfactual analysis...")
    print("-" * 60)
    try:
        # Use middle of training period as intervention date
        intervention_date = train_data["date"].iloc[len(train_data) // 2]

        # Create full data series for counterfactual
        full_data = pd.Series(
            merged_data["weekly_cases"].values,
            index=pd.to_datetime(merged_data["date"]),
        )

        counterfactual_results = counterfactual_analysis(
            full_data, intervention_date, test_dates, seasonal_periods=52
        )
        print("✓ Counterfactual forecast generated")

        # Estimate avoided cases
        if len(test_cases) == len(counterfactual_results["counterfactual_forecast"]):
            avoided_results = estimate_avoided_cases(
                test_cases, counterfactual_results["counterfactual_forecast"]
            )
            print("✓ Avoided cases estimated")
        else:
            avoided_results = None
            print("✗ Avoided cases: Length mismatch")
    except Exception as e:
        print(f"✗ Counterfactual error: {e}")
        counterfactual_results = None
        avoided_results = None

    # Step 8: Scenario simulations
    print("\n[Step 8] Running scenario simulations...")
    print("-" * 60)

    # Early vaccination
    try:
        early_vacc_scenario = simulate_early_vaccination(weeks_earlier=4)
        print("✓ Early vaccination scenario simulated")
    except Exception as e:
        print(f"✗ Early vaccination error: {e}")
        early_vacc_scenario = None

    # Delayed lockdown
    try:
        from s04_preprocess_data import load_oxcgrt_data

        oxcgrt_df = load_oxcgrt_data()
        cases_df = merged_data[["date", "weekly_cases"]].copy()

        delayed_lockdown_scenario = simulate_delayed_lockdown(
            cases_df, oxcgrt_df, delay_weeks=2
        )
        print("✓ Delayed lockdown scenario simulated")
    except Exception as e:
        print(f"✗ Delayed lockdown error: {e}")
        delayed_lockdown_scenario = None

    # Step 9: Generate visualizations
    print("\n[Step 9] Generating visualizations...")
    print("-" * 60)

    plot_dir = save_all_plots("data/processed/plots")

    try:
        # Forecast comparison
        if forecasts:
            fig1 = plot_forecast_comparison(
                test_cases,
                forecasts,
                dates=test_dates,
                title="Forecast Model Comparison",
            )
            plt_path1 = Path(plot_dir) / "forecast_comparison.png"
            fig1.savefig(plt_path1, dpi=300, bbox_inches="tight")
            plt.close(fig1)
            print(f"✓ Saved: {plt_path1}")
    except Exception as e:
        print(f"✗ Forecast plot error: {e}")

    try:
        # CUSUM plot
        if cusum_results is not None:
            fig2 = plot_cusum(cusum_results, dates=test_dates)
            plt_path2 = Path(plot_dir) / "cusum_detection.png"
            fig2.savefig(plt_path2, dpi=300, bbox_inches="tight")
            plt.close(fig2)
            print(f"✓ Saved: {plt_path2}")
    except Exception as e:
        print(f"✗ CUSUM plot error: {e}")

    try:
        # BOCPD heatmap
        if bocpd_results is not None:
            fig3 = plot_bocpd_heatmap(bocpd_results, dates=train_dates)
            plt_path3 = Path(plot_dir) / "bocpd_heatmap.png"
            fig3.savefig(plt_path3, dpi=300, bbox_inches="tight")
            plt.close(fig3)
            print(f"✓ Saved: {plt_path3}")
    except Exception as e:
        print(f"✗ BOCPD plot error: {e}")

    try:
        # Counterfactual curve
        if counterfactual_results is not None:
            fig4 = plot_counterfactual_curve(
                test_cases,
                counterfactual_results["counterfactual_forecast"],
                dates=test_dates,
                intervention_date=intervention_date,
            )
            plt_path4 = Path(plot_dir) / "counterfactual_analysis.png"
            fig4.savefig(plt_path4, dpi=300, bbox_inches="tight")
            plt.close(fig4)
            print(f"✓ Saved: {plt_path4}")
    except Exception as e:
        print(f"✗ Counterfactual plot error: {e}")

    try:
        # Scenario bar chart
        scenarios = {}
        if avoided_results is not None:
            scenarios["Observed"] = np.sum(test_cases)
            scenarios["Counterfactual"] = counterfactual_results[
                "counterfactual_forecast"
            ]["counterfactual_forecast"].sum()
            scenarios["Avoided"] = avoided_results["total_stats"]["total_avoided"]

        if scenarios:
            fig5 = plot_scenario_bar_chart(scenarios, title="Scenario Comparison")
            plt_path5 = Path(plot_dir) / "scenario_comparison.png"
            fig5.savefig(plt_path5, dpi=300, bbox_inches="tight")
            plt.close(fig5)
            print(f"✓ Saved: {plt_path5}")
    except Exception as e:
        print(f"✗ Scenario plot error: {e}")

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\nResults saved to: {Path('data/processed').absolute()}")
    print(f"Plots saved to: {Path(plot_dir).absolute()}")


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")  # Use non-interactive backend
    import matplotlib.pyplot as plt

    main()

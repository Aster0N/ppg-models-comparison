from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SOURCE_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SOURCE_DIR not in sys.path:
    sys.path.insert(0, _SOURCE_DIR)

from config import RESULTS_DIR

MODEL_LABELS = {
    "papagei_s": "PaPaGei",
    "pulseppg": "PulsePPG",
}
REGRESSOR_LABELS = {
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "Gradient Boosting",
}


def build_method_label(model_name: str, regressor_name: str) -> str:
    model_label = MODEL_LABELS.get(model_name, model_name)
    regressor_label = REGRESSOR_LABELS.get(regressor_name, regressor_name)
    return f"{model_label} + {regressor_label}"


def build_method_order(method_ids: list[str]) -> list[str]:
    preferred_order = ["peak_baseline"]
    for model_name in ("papagei_s", "pulseppg"):
        for regressor_name in ("ridge", "random_forest", "hist_gradient_boosting"):
            preferred_order.append(f"{model_name}_{regressor_name}")
    for method_id in method_ids:
        if method_id not in preferred_order:
            preferred_order.append(method_id)
    return [method_id for method_id in preferred_order if method_id in method_ids]


def build_comparison_frame(regressor_predictions_path: str, baseline_predictions_path: str) -> pd.DataFrame:
    regressor_predictions = pd.read_csv(regressor_predictions_path)
    regressor_predictions = regressor_predictions.dropna(subset=["hr", "predicted_hr_bpm"])
    regressor_predictions = regressor_predictions[
        np.isfinite(regressor_predictions["hr"]) & np.isfinite(regressor_predictions["predicted_hr_bpm"])
    ].copy()
    regressor_predictions["method_id"] = (
        regressor_predictions["model_name"].astype(str) + "_" + regressor_predictions["regressor_name"].astype(str)
    )
    regressor_predictions["method_label"] = [
        build_method_label(model_name, regressor_name)
        for model_name, regressor_name in zip(
            regressor_predictions["model_name"],
            regressor_predictions["regressor_name"],
        )
    ]
    regressor_frame = regressor_predictions[
        ["method_id", "method_label", "participant_id", "hr", "predicted_hr_bpm"]
    ].rename(columns={"hr": "true_hr_bpm"})

    comparison_frames = [regressor_frame]

    if os.path.exists(baseline_predictions_path):
        reference_keys = regressor_frame[["participant_id"]].copy()
        reference_keys["windowNumber"] = regressor_predictions["windowNumber"].to_numpy()
        reference_keys = reference_keys.drop_duplicates()

        baseline_predictions = pd.read_csv(baseline_predictions_path)
        baseline_predictions = baseline_predictions.dropna(subset=["hr", "predicted_hr_bpm"])
        baseline_predictions = baseline_predictions[
            np.isfinite(baseline_predictions["hr"]) & np.isfinite(baseline_predictions["predicted_hr_bpm"])
        ].copy()
        matched_baseline = baseline_predictions.merge(
            reference_keys,
            on=["participant_id", "windowNumber"],
            how="inner",
        )
        if not matched_baseline.empty:
            matched_baseline = matched_baseline[["participant_id", "hr", "predicted_hr_bpm"]].rename(
                columns={"hr": "true_hr_bpm"}
            )
            matched_baseline["method_id"] = "peak_baseline"
            matched_baseline["method_label"] = "Peak baseline"
            comparison_frames.append(matched_baseline)

    comparison = pd.concat(comparison_frames, ignore_index=True)
    method_order = build_method_order(comparison["method_id"].drop_duplicates().tolist())
    comparison["method_id"] = pd.Categorical(comparison["method_id"], categories=method_order, ordered=True)
    comparison = comparison.sort_values(["method_id", "participant_id", "true_hr_bpm"]).reset_index(drop=True)
    comparison["method_id"] = comparison["method_id"].astype(str)
    return comparison


def calculate_metrics(
    method_id: str,
    method_label: str,
    true_heart_rates: np.ndarray,
    predicted_heart_rates: np.ndarray,
    participant_ids: np.ndarray,
) -> dict[str, object]:
    errors = predicted_heart_rates - true_heart_rates
    return {
        "method_id": method_id,
        "method_label": method_label,
        "n_windows": int(len(errors)),
        "n_participants": int(len(np.unique(participant_ids))),
        "mae_bpm": float(np.mean(np.abs(errors))),
        "rmse_bpm": float(np.sqrt(np.mean(errors**2))),
    }


def calculate_summary_metrics(comparison: pd.DataFrame) -> pd.DataFrame:
    summary_rows: list[dict[str, object]] = []
    for method_id, method_frame in comparison.groupby("method_id", sort=False):
        summary_rows.append(
            calculate_metrics(
                method_id=method_id,
                method_label=str(method_frame["method_label"].iloc[0]),
                true_heart_rates=method_frame["true_hr_bpm"].to_numpy(dtype=np.float64),
                predicted_heart_rates=method_frame["predicted_hr_bpm"].to_numpy(dtype=np.float64),
                participant_ids=method_frame["participant_id"].to_numpy(),
            )
        )
    return pd.DataFrame(summary_rows)


def calculate_per_participant_metrics(comparison: pd.DataFrame) -> pd.DataFrame:
    metric_rows: list[dict[str, object]] = []
    for (method_id, participant_id), method_frame in comparison.groupby(
        ["method_id", "participant_id"], sort=False
    ):
        row = calculate_metrics(
            method_id=method_id,
            method_label=str(method_frame["method_label"].iloc[0]),
            true_heart_rates=method_frame["true_hr_bpm"].to_numpy(dtype=np.float64),
            predicted_heart_rates=method_frame["predicted_hr_bpm"].to_numpy(dtype=np.float64),
            participant_ids=method_frame["participant_id"].to_numpy(),
        )
        row["participant_id"] = int(participant_id)
        metric_rows.append(row)
    return pd.DataFrame(metric_rows)


def save_scatter_plot(method_frame: pd.DataFrame, method_label: str, summary_row: pd.Series, plot_path: str) -> None:
    true_heart_rates = method_frame["true_hr_bpm"].to_numpy(dtype=np.float64)
    predicted_heart_rates = method_frame["predicted_hr_bpm"].to_numpy(dtype=np.float64)

    figure, axes = plt.subplots(figsize=(6.4, 5.6))
    axes.scatter(true_heart_rates, predicted_heart_rates, s=7, alpha=0.15, edgecolors="none", color="#1f77b4")
    axis_minimum = float(min(true_heart_rates.min(), predicted_heart_rates.min()))
    axis_maximum = float(max(true_heart_rates.max(), predicted_heart_rates.max()))
    axes.plot([axis_minimum, axis_maximum], [axis_minimum, axis_maximum], color="black", linestyle="--", linewidth=1)
    axes.set_xlim(axis_minimum, axis_maximum)
    axes.set_ylim(axis_minimum, axis_maximum)
    axes.set_aspect("equal", adjustable="box")
    axes.set_xlabel("Reference HR (bpm)")
    axes.set_ylabel("Predicted HR (bpm)")
    axes.set_title(
        f"{method_label}\nMAE={summary_row['mae_bpm']:.2f} bpm, RMSE={summary_row['rmse_bpm']:.2f} bpm"
    )
    axes.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)


def save_error_histogram(method_frame: pd.DataFrame, method_label: str, plot_path: str) -> None:
    errors = (
        method_frame["predicted_hr_bpm"].to_numpy(dtype=np.float64)
        - method_frame["true_hr_bpm"].to_numpy(dtype=np.float64)
    )

    figure, axes = plt.subplots(figsize=(6.4, 4.8))
    axes.hist(errors, bins=80, color="#9467bd", edgecolor="none", alpha=0.85)
    axes.axvline(0.0, color="black", linestyle="--", linewidth=1)
    axes.set_xlabel("Predicted HR - Reference HR (bpm)")
    axes.set_ylabel("Number of windows")
    axes.set_title(f"{method_label}: error distribution")
    axes.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)


def save_bland_altman_plot(method_frame: pd.DataFrame, method_label: str, plot_path: str) -> None:
    true_heart_rates = method_frame["true_hr_bpm"].to_numpy(dtype=np.float64)
    predicted_heart_rates = method_frame["predicted_hr_bpm"].to_numpy(dtype=np.float64)
    heart_rate_means = (true_heart_rates + predicted_heart_rates) / 2.0
    differences = predicted_heart_rates - true_heart_rates
    mean_difference = float(np.mean(differences))
    difference_standard_deviation = float(np.std(differences, ddof=1))
    upper_limit = mean_difference + 1.96 * difference_standard_deviation
    lower_limit = mean_difference - 1.96 * difference_standard_deviation

    figure, axes = plt.subplots(figsize=(6.4, 5.6))
    axes.scatter(heart_rate_means, differences, s=7, alpha=0.15, edgecolors="none", color="#2ca02c")
    axes.axhline(mean_difference, color="black", linestyle="--", linewidth=1, label=f"bias = {mean_difference:.2f}")
    axes.axhline(upper_limit, color="red", linestyle=":", linewidth=1, label="+1.96 SD")
    axes.axhline(lower_limit, color="red", linestyle=":", linewidth=1, label="-1.96 SD")
    axes.set_xlabel("Mean HR (reference and predicted) (bpm)")
    axes.set_ylabel("Predicted HR - Reference HR (bpm)")
    axes.set_title(f"{method_label}: Bland-Altman plot")
    axes.grid(alpha=0.25)
    axes.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Метрики и графики для сравнения методов оценки ЧСС")
    parser.add_argument(
        "--predictions",
        type=str,
        default=os.path.join(RESULTS_DIR, "trained_regressors", "regressor_predictions.csv"),
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=os.path.join(RESULTS_DIR, "baseline", "peak_hr_predictions.csv"),
    )
    parser.add_argument("--output-dir", type=str, default=os.path.join(RESULTS_DIR, "evaluation"))
    args = parser.parse_args()

    comparison = build_comparison_frame(args.predictions, args.baseline)
    if comparison.empty:
        raise ValueError("Нет данных для оценки: проверьте входные CSV с предсказаниями")

    plots_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    summary_metrics = calculate_summary_metrics(comparison)
    per_participant_metrics = calculate_per_participant_metrics(comparison)

    summary_metrics_path = os.path.join(args.output_dir, "metrics_comparison.csv")
    per_participant_metrics_path = os.path.join(args.output_dir, "metrics_per_participant.csv")
    summary_metrics.to_csv(summary_metrics_path, index=False)
    per_participant_metrics.to_csv(per_participant_metrics_path, index=False)

    summary_rows = summary_metrics.set_index("method_id")
    for method_id, method_frame in comparison.groupby("method_id", sort=False):
        method_label = str(method_frame["method_label"].iloc[0])
        save_scatter_plot(
            method_frame=method_frame,
            method_label=method_label,
            summary_row=summary_rows.loc[method_id],
            plot_path=os.path.join(plots_dir, f"{method_id}_scatter.png"),
        )
        save_error_histogram(
            method_frame=method_frame,
            method_label=method_label,
            plot_path=os.path.join(plots_dir, f"{method_id}_error_histogram.png"),
        )
        save_bland_altman_plot(
            method_frame=method_frame,
            method_label=method_label,
            plot_path=os.path.join(plots_dir, f"{method_id}_bland_altman.png"),
        )

    print(summary_metrics[["method_label", "n_windows", "n_participants", "mae_bpm", "rmse_bpm"]].to_string(index=False))
    print(f"===== таблицы: {summary_metrics_path}, {per_participant_metrics_path}")
    print(f"===== графики: {plots_dir}")


if __name__ == "__main__":
    main()

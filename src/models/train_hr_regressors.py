from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SOURCE_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SOURCE_DIR not in sys.path:
    sys.path.insert(0, _SOURCE_DIR)

from config import DATA_PROCESSED_DIR, RESULTS_DIR

EMBEDDING_FILES = {
    "papagei_s": "embeddings_papagei_s.npz",
    "pulseppg": "embeddings_pulseppg.npz",
}


def calculate_mae_rmse(true_heart_rates: np.ndarray, predicted_heart_rates: np.ndarray) -> tuple[float, float]:
    mean_absolute_error_value = float(mean_absolute_error(true_heart_rates, predicted_heart_rates))
    root_mean_squared_error_value = float(np.sqrt(mean_squared_error(true_heart_rates, predicted_heart_rates)))
    return mean_absolute_error_value, root_mean_squared_error_value


def make_regressors(random_state: int) -> dict[str, object]:
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=50,
            max_depth=10,
            max_features=64,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_state,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.1,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=0.0,
            random_state=random_state,
        ),
    }


def load_embedding_data(embedding_path: str, participant_limit: int | None) -> dict[str, np.ndarray]:
    with np.load(embedding_path) as embedding_file:
        embeddings = np.asarray(embedding_file["embeddings"], dtype=np.float32)
        participant_ids = np.asarray(embedding_file["participant_id"], dtype=np.int64)
        true_heart_rates = np.asarray(embedding_file["hr"], dtype=np.float32)
        window_numbers = np.asarray(embedding_file["windowNumber"], dtype=np.int64)

    valid_row_mask = (
        np.isfinite(embeddings).all(axis=1)
        & np.isfinite(true_heart_rates)
        & np.isfinite(participant_ids)
        & np.isfinite(window_numbers)
    )
    if participant_limit is not None:
        selected_participants = np.unique(participant_ids)[:participant_limit]
        valid_row_mask = valid_row_mask & np.isin(participant_ids, selected_participants)

    return {
        "embeddings": embeddings[valid_row_mask],
        "participant_id": participant_ids[valid_row_mask],
        "hr": true_heart_rates[valid_row_mask],
        "windowNumber": window_numbers[valid_row_mask],
    }


def evaluate_model_embeddings(
    model_name: str,
    embedding_data: dict[str, np.ndarray],
    regressor_names: list[str],
    n_splits: int,
    random_state: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], pd.DataFrame]:
    embeddings = embedding_data["embeddings"]
    participant_ids = embedding_data["participant_id"]
    true_heart_rates = embedding_data["hr"]
    window_numbers = embedding_data["windowNumber"]

    unique_participant_count = len(np.unique(participant_ids))
    if n_splits > unique_participant_count:
        raise ValueError(f"n_splits={n_splits} больше числа участников={unique_participant_count}")

    group_kfold = GroupKFold(n_splits=n_splits)
    all_regressors = make_regressors(random_state=random_state)
    fold_results: list[dict[str, object]] = []
    summary_results: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []

    for regressor_name in regressor_names:
        regressor_template = all_regressors[regressor_name]
        out_of_fold_predictions = np.full(len(true_heart_rates), np.nan, dtype=np.float32)

        for fold_index, (train_indices, test_indices) in enumerate(
            group_kfold.split(embeddings, true_heart_rates, participant_ids),
            start=1,
        ):
            fitted_regressor = clone(regressor_template)
            fitted_regressor.fit(embeddings[train_indices], true_heart_rates[train_indices])
            fold_predictions = np.asarray(fitted_regressor.predict(embeddings[test_indices]), dtype=np.float32)
            out_of_fold_predictions[test_indices] = fold_predictions

            fold_mae, fold_rmse = calculate_mae_rmse(true_heart_rates[test_indices], fold_predictions)
            fold_results.append(
                {
                    "model_name": model_name,
                    "regressor_name": regressor_name,
                    "fold_index": fold_index,
                    "n_windows": len(test_indices),
                    "mae_bpm": fold_mae,
                    "rmse_bpm": fold_rmse,
                }
            )

        valid_prediction_mask = np.isfinite(out_of_fold_predictions)
        overall_mae, overall_rmse = calculate_mae_rmse(
            true_heart_rates[valid_prediction_mask],
            out_of_fold_predictions[valid_prediction_mask],
        )
        summary_results.append(
            {
                "model_name": model_name,
                "regressor_name": regressor_name,
                "split": f"GroupKFold({n_splits}) out-of-fold",
                "n_windows": int(valid_prediction_mask.sum()),
                "mae_bpm": overall_mae,
                "rmse_bpm": overall_rmse,
            }
        )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "model_name": model_name,
                    "regressor_name": regressor_name,
                    "participant_id": participant_ids,
                    "windowNumber": window_numbers,
                    "hr": true_heart_rates,
                    "predicted_hr_bpm": out_of_fold_predictions,
                }
            )
        )

    return fold_results, summary_results, pd.concat(prediction_frames, ignore_index=True)


def calculate_peak_baseline_summary(
    embedding_data: dict[str, np.ndarray],
    baseline_csv_path: str,
) -> dict[str, object] | None:
    if not os.path.exists(baseline_csv_path):
        return None

    baseline_predictions = pd.read_csv(baseline_csv_path)
    required_columns = {"participant_id", "windowNumber", "hr", "predicted_hr_bpm"}
    if not required_columns.issubset(baseline_predictions.columns):
        return None

    reference_keys = pd.DataFrame(
        {
            "participant_id": embedding_data["participant_id"],
            "windowNumber": embedding_data["windowNumber"],
        }
    )
    matched_predictions = baseline_predictions.merge(reference_keys, on=["participant_id", "windowNumber"], how="inner")
    matched_predictions = matched_predictions.dropna(subset=["hr", "predicted_hr_bpm"])
    if matched_predictions.empty:
        return None

    baseline_mae, baseline_rmse = calculate_mae_rmse(
        matched_predictions["hr"].to_numpy(dtype=np.float32),
        matched_predictions["predicted_hr_bpm"].to_numpy(dtype=np.float32),
    )
    return {
        "model_name": "peak_baseline",
        "regressor_name": "-",
        "split": "same_windows_as_embeddings",
        "n_windows": len(matched_predictions),
        "mae_bpm": baseline_mae,
        "rmse_bpm": baseline_rmse,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение регрессоров ЧСС по эмбеддингам PaPaGei и PulsePPG")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--participant-limit", type=int, default=None, help="Ограничить число участников для smoke-проверки")
    parser.add_argument(
        "--regressors",
        type=str,
        default="ridge,random_forest,hist_gradient_boosting",
        help="Список регрессоров через запятую",
    )
    args = parser.parse_args()

    regressor_names = [name.strip() for name in args.regressors.split(",") if name.strip()]
    available_regressors = set(make_regressors(random_state=args.random_state))
    unknown_regressors = [name for name in regressor_names if name not in available_regressors]
    if unknown_regressors:
        raise ValueError(f"Неизвестные регрессоры: {unknown_regressors}")

    output_dir = os.path.join(RESULTS_DIR, "trained_regressors")
    os.makedirs(output_dir, exist_ok=True)

    all_fold_results: list[dict[str, object]] = []
    all_summary_results: list[dict[str, object]] = []
    all_predictions: list[pd.DataFrame] = []
    reference_embedding_data: dict[str, np.ndarray] | None = None

    for model_name, embedding_file_name in EMBEDDING_FILES.items():
        embedding_path = os.path.join(DATA_PROCESSED_DIR, embedding_file_name)
        if not os.path.exists(embedding_path):
            print(f"===== пропущено: {embedding_path} не найден")
            continue

        embedding_data = load_embedding_data(embedding_path, participant_limit=args.participant_limit)
        if reference_embedding_data is None:
            reference_embedding_data = embedding_data

        fold_results, summary_results, predictions = evaluate_model_embeddings(
            model_name=model_name,
            embedding_data=embedding_data,
            regressor_names=regressor_names,
            n_splits=args.n_splits,
            random_state=args.random_state,
        )
        all_fold_results.extend(fold_results)
        all_summary_results.extend(summary_results)
        all_predictions.append(predictions)

    if reference_embedding_data is not None:
        baseline_summary = calculate_peak_baseline_summary(
            embedding_data=reference_embedding_data,
            baseline_csv_path=os.path.join(RESULTS_DIR, "baseline", "peak_hr_predictions.csv"),
        )
        if baseline_summary is not None:
            all_summary_results.append(baseline_summary)

    fold_metrics_path = os.path.join(output_dir, "regressor_fold_metrics.csv")
    summary_metrics_path = os.path.join(output_dir, "regressor_summary_metrics.csv")
    predictions_path = os.path.join(output_dir, "regressor_predictions.csv")

    pd.DataFrame(all_fold_results).to_csv(fold_metrics_path, index=False)
    pd.DataFrame(all_summary_results).to_csv(summary_metrics_path, index=False)
    if all_predictions:
        pd.concat(all_predictions, ignore_index=True).to_csv(predictions_path, index=False)

    print(pd.DataFrame(all_summary_results).to_string(index=False))
    print(f"===== сохранено в {output_dir}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyPPG.preproc as pyppg_preprocessing
from dotmap import DotMap
from scipy.signal import resample_poly

_SOURCE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SOURCE_DIR not in sys.path:
    sys.path.insert(0, _SOURCE_DIR)

from config import DATA_PROCESSED_DIR

PAPAGEI_SAMPLING_RATE_HZ = 125
PULSEPPG_SAMPLING_RATE_HZ = 50
WINDOW_DURATION_SECONDS = 10
PAPAGEI_WINDOW_SAMPLES = PAPAGEI_SAMPLING_RATE_HZ * WINDOW_DURATION_SECONDS
PULSEPPG_WINDOW_SAMPLES = PULSEPPG_SAMPLING_RATE_HZ * WINDOW_DURATION_SECONDS


def parse_ppg_values(ppg_text: str) -> np.ndarray:
    """Преобразует строку значений PPG ('v1;v2;...') в массив float."""
    if ppg_text is None:
        return np.array([], dtype=float)
    text = str(ppg_text).strip()
    if not text:
        return np.array([], dtype=float)
    return np.array([float(value) for value in text.split(";")], dtype=float)


def resample_signal(signal_values: np.ndarray, source_sampling_rate_hz: int, target_sampling_rate_hz: int) -> np.ndarray:
    """Ресемплирует сигнал с source_sampling_rate_hz в target_sampling_rate_hz.

    Используется resample_poly для целочисленного отношения частот (25->125, 25->50).
    """
    signal_values = np.asarray(signal_values, dtype=float)
    if len(signal_values) == 0:
        return np.array([], dtype=float)
    up_factor = target_sampling_rate_hz
    down_factor = source_sampling_rate_hz
    return resample_poly(signal_values, up=up_factor, down=down_factor).astype(np.float32)


def create_papagei_preprocessor():
    smoothing_windows = {"ppg": 50, "vpg": 10, "apg": 10, "jpg": 10}
    return pyppg_preprocessing.Preprocess(
        fL=0.5,
        fH=12,
        order=4,
        sm_wins=smoothing_windows,
    )


def preprocess_papagei_signal(
    signal_values: np.ndarray,
    papagei_preprocessor,
    sampling_rate_hz: int = PAPAGEI_SAMPLING_RATE_HZ,
) -> np.ndarray:
    signal_container = DotMap()
    signal_container.v = np.asarray(signal_values, dtype=float)
    signal_container.fs = sampling_rate_hz
    signal_container.filtering = True
    filtered_signal = papagei_preprocessor.get_signals(signal_container)[0]
    return np.asarray(filtered_signal, dtype=np.float32)


def normalize_per_window_zscore(signal_values: np.ndarray) -> np.ndarray:
    """Z-score нормализация в пределах одного окна: (x - mean) / std.

    Не использует статистики других окон/участников, поэтому не создаёт утечки между split.
    """
    signal_values = np.asarray(signal_values, dtype=np.float32)
    mean_value = float(np.mean(signal_values))
    std_value = float(np.std(signal_values))
    if std_value == 0.0 or not np.isfinite(std_value):
        return signal_values - mean_value
    return (signal_values - mean_value) / std_value


def prepare_model_inputs(
    windows_csv_path: str | None = None,
    source_sampling_rate_hz: int = 25,
    limit_rows: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Готовит входы для PaPaGei и PulsePPG из windows_resampled.csv.

    Возвращает два словаря с ключами: signal, participant_id, hr, windowNumber.
    signal имеет форму (N, 1, L), где L=1250 для PaPaGei и L=500 для PulsePPG.
    """
    if windows_csv_path is None:
        windows_csv_path = os.path.join(DATA_PROCESSED_DIR, "windows_resampled.csv")

    windows = pd.read_csv(windows_csv_path)
    if limit_rows is not None:
        windows = windows.head(limit_rows)

    papagei_preprocessor = create_papagei_preprocessor()
    papagei_signals: list[np.ndarray] = []
    pulseppg_signals: list[np.ndarray] = []
    participant_ids: list[int] = []
    heart_rates: list[float] = []
    window_numbers: list[int] = []

    for row in windows.itertuples(index=False):
        signal_values = parse_ppg_values(row.ppg)
        if len(signal_values) == 0 or not np.isfinite(signal_values).all():
            continue
        if pd.isna(row.hr):
            continue

        papagei_signal = resample_signal(signal_values, source_sampling_rate_hz, PAPAGEI_SAMPLING_RATE_HZ)
        pulseppg_signal = resample_signal(signal_values, source_sampling_rate_hz, PULSEPPG_SAMPLING_RATE_HZ)

        if len(papagei_signal) != PAPAGEI_WINDOW_SAMPLES or len(pulseppg_signal) != PULSEPPG_WINDOW_SAMPLES:
            continue

        # PaPaGei: предобработка pyPPG 0.5-12 Гц после ресемплинга к 125 Гц.
        papagei_signal = preprocess_papagei_signal(
            signal_values=papagei_signal,
            papagei_preprocessor=papagei_preprocessor,
            sampling_rate_hz=PAPAGEI_SAMPLING_RATE_HZ,
        )
        # PulsePPG: z-score нормализация (per-window, без утечки).
        pulseppg_signal = normalize_per_window_zscore(pulseppg_signal)

        papagei_signals.append(papagei_signal.reshape(1, PAPAGEI_WINDOW_SAMPLES))
        pulseppg_signals.append(pulseppg_signal.reshape(1, PULSEPPG_WINDOW_SAMPLES))
        participant_ids.append(int(row.participant_id))
        heart_rates.append(float(row.hr))
        window_numbers.append(int(row.windowNumber))

    papagei_data = {
        "signal": np.asarray(papagei_signals, dtype=np.float32),
        "participant_id": np.asarray(participant_ids, dtype=np.int64),
        "hr": np.asarray(heart_rates, dtype=np.float32),
        "windowNumber": np.asarray(window_numbers, dtype=np.int64),
    }
    pulseppg_data = {
        "signal": np.asarray(pulseppg_signals, dtype=np.float32),
        "participant_id": np.asarray(participant_ids, dtype=np.int64),
        "hr": np.asarray(heart_rates, dtype=np.float32),
        "windowNumber": np.asarray(window_numbers, dtype=np.int64),
    }
    return papagei_data, pulseppg_data


def save_model_inputs(papagei_data: dict[str, np.ndarray], pulseppg_data: dict[str, np.ndarray], output_dir: str | None = None) -> tuple[str, str]:
    """Сохраняет подготовленные входы в npz."""
    if output_dir is None:
        output_dir = DATA_PROCESSED_DIR
    os.makedirs(output_dir, exist_ok=True)

    papagei_path = os.path.join(output_dir, "windows_for_papagei.npz")
    pulseppg_path = os.path.join(output_dir, "windows_for_pulseppg.npz")
    np.savez_compressed(papagei_path, **papagei_data)
    np.savez_compressed(pulseppg_path, **pulseppg_data)
    return papagei_path, pulseppg_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка окон PPG для PaPaGei и PulsePPG")
    parser.add_argument("--limit", type=int, default=None, help="Ограничить число окон (для smoke-проверки)")
    parser.add_argument("--windows-csv", type=str, default=None, help="Путь к CSV с окнами")
    args = parser.parse_args()

    papagei_data, pulseppg_data = prepare_model_inputs(
        windows_csv_path=args.windows_csv,
        limit_rows=args.limit,
    )
    papagei_path, pulseppg_path = save_model_inputs(papagei_data, pulseppg_data)

    print(f"===== PaPaGei:  {papagei_data['signal'].shape} {papagei_path}")
    print(f"===== PulsePPG: {pulseppg_data['signal'].shape} {pulseppg_path}")
    print(f"===== Окон: {len(papagei_data['hr'])}, участников: {len(np.unique(papagei_data['participant_id']))}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from config import DATA_PROCESSED_DIR, RESULTS_DIR


def parse_ppg_values(ppg_text: str) -> np.ndarray:
    """Преобразует строку значений PPG ('v1;v2;...') в массив чисел."""
    if ppg_text is None:
        return np.array([], dtype=float)
    text = str(ppg_text).strip()
    if not text:
        return np.array([], dtype=float)
    return np.array([float(value) for value in text.split(";")], dtype=float)


def bandpass_filter_ppg(
    signal_values: np.ndarray,
    sampling_rate_hz: float,
    low_cutoff_hz: float = 0.7,
    high_cutoff_hz: float = 3.5,
    filter_order: int = 4,
) -> np.ndarray:
    """Фильтрация сигнала в указанном диапазоне
    	signal_values - исходные сигналы массивом
      sampling_rate_hz - частота дискретизации
      low_cutoff_hz - нижняя граница (Гц)
      high_cutoff_hz - верхняя граница (Гц)
      filter_order - порядок фильтра Баттерворта
    """
    signal_values = np.asarray(signal_values, dtype=float)
    # проверка нужна, чтобы не применять фильтр к слишком короткому сигналу (по кол-ву отсчётов)
    # 12 - просто дополнительный нижний порог, чтобы сигнал содержал хотя бы некоторое кол-во отсчётов
    if len(signal_values) < max(filter_order * 3, 12):
        return signal_values
    
		# частота Найквиста и нормализация значений
    nyquist_frequency_hz = sampling_rate_hz / 2.0
    low_normalized = low_cutoff_hz / nyquist_frequency_hz
    high_normalized = high_cutoff_hz / nyquist_frequency_hz
    # проверка нужна, т.к. нормализованные значения находятся (0; 1)
    if high_normalized >= 1.0:
        high_normalized = 0.99

		# фильтр Баттерворта (задаётся в долях от частоты Найквиста)
    numerator_coefficients, denominator_coefficients = butter(
        filter_order,
        [low_normalized, high_normalized],
        btype="bandpass",
    )
    # фильтрация (выполняется дважды - в прямом и обратном направлении)
    # позволяет избежать возможный фазовый сдвиг, который может сместить пики
    filtered_signal = filtfilt(
        numerator_coefficients,
        denominator_coefficients,
        signal_values,
    )
    return filtered_signal


def estimate_heart_rate_by_peaks(
    ppg_values: np.ndarray,
    sampling_rate_hz: float = 25.0,
    min_heart_rate_bpm: float = 40.0,
    max_heart_rate_bpm: float = 220.0,
    prominence_std_factor: float = 0.5,
) -> float:
    """Оценивает ЧСС (bpm) по пикам PPG в одном окне
    
    Возвращает NaN, если сигнал слишком короткий
    """
    signal_values = np.asarray(ppg_values, dtype=float)
    # необходимое число отсчётов
    minimum_samples = int(sampling_rate_hz * 2)
    if len(signal_values) < minimum_samples:
        return float("nan")
    if not np.isfinite(signal_values).all():
        return float("nan")

    filtered_signal = bandpass_filter_ppg(
        signal_values=signal_values,
        sampling_rate_hz=sampling_rate_hz,
        low_cutoff_hz=0.7,
        high_cutoff_hz=3.5,
        filter_order=4,
    )
    """
    Минимальное расстояние между пиками. Не позволяет алгоритму находить пики, которые находятся очень близко
    друг к другу. Т.к. если пики оказались слишком близко, это могут быть выбросы.
    Минимальный интервал между сокращениями при максимальной ЧСС определяется как 60 / max_heart_rate_bpm
    """
    minimum_distance_samples = max(
        1,
        int(sampling_rate_hz * 60.0 / max_heart_rate_bpm),
    )

    # стандартное отклонение (характеризует разброс значений относительно среднего)
    signal_standard_deviation = float(np.std(filtered_signal))
    """
    Минимальная значимость пика. Характеризует то, насколько пик выделяется относительно 
    окружающих его участков сигнала. prominence_std_factor - пороговое значение, позволяет
    отсекать часть незначительных колебаний
    """
    minimum_prominence = prominence_std_factor * signal_standard_deviation

    peak_indices, _ = find_peaks(
        filtered_signal,
        distance=minimum_distance_samples,
        prominence=minimum_prominence,
    )

    if len(peak_indices) < 2:
        return float("nan")

    # интервалы между соседними пиками в секундах
    intervals_seconds = np.diff(peak_indices) / sampling_rate_hz
    #### pd.DataFrame(intervals_seconds).head(10)

    # valid_intervals_seconds исключает интервалы, находящиеся за пределами допустимого диапазона
    minimum_interval_seconds = 60.0 / max_heart_rate_bpm
    maximum_interval_seconds = 60.0 / min_heart_rate_bpm
    valid_intervals_seconds = intervals_seconds[
        (intervals_seconds >= minimum_interval_seconds)
        & (intervals_seconds <= maximum_interval_seconds)
    ]
    if len(valid_intervals_seconds) == 0:
        return float("nan")

    # ЧСС = 60 сек / длительность одного сердечного интервала в секундах
    heart_rate_bpm = 60.0 / float(np.median(valid_intervals_seconds))
    if heart_rate_bpm < min_heart_rate_bpm or heart_rate_bpm > max_heart_rate_bpm:
        return float("nan")
    return heart_rate_bpm


def estimate_heart_rate_for_windows(
    windows_csv_path: str | None = None,
    sampling_rate_hz: float = 25.0,
    limit_rows: int | None = None,
) -> pd.DataFrame:
    """Для каждого окна из общего .csv рассчитывает ЧСС"""
    if windows_csv_path is None:
        windows_csv_path = os.path.join(DATA_PROCESSED_DIR, "windows_resampled.csv")

    windows = pd.read_csv(windows_csv_path)
    if limit_rows is not None:
        windows = windows.head(limit_rows)

    predicted_heart_rates: list[float] = []
    for row in windows.itertuples(index=False):
        ppg_values = parse_ppg_values(row.ppg)
        predicted_heart_rate_bpm = estimate_heart_rate_by_peaks(
            ppg_values=ppg_values,
            sampling_rate_hz=sampling_rate_hz,
        )
        predicted_heart_rates.append(predicted_heart_rate_bpm)

    result = windows[["participant_id", "windowNumber", "startTime", "endTime", "nSamples", "hr"]].copy()
    result["predicted_hr_bpm"] = predicted_heart_rates
    return result


def run_peak_baseline(
    windows_csv_path: str | None = None,
    sampling_rate_hz: float = 25.0,
) -> pd.DataFrame:
    """Запускает peak-baseline по всем окнам и сохраняет результат в results/"""
    predictions = estimate_heart_rate_for_windows(
        windows_csv_path=windows_csv_path,
        sampling_rate_hz=sampling_rate_hz,
    )
    output_dir = os.path.join(RESULTS_DIR, "baseline")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "peak_hr_predictions.csv")
    predictions.to_csv(output_path, index=False)

    valid_predictions = predictions.dropna(subset=["predicted_hr_bpm", "hr"])
    if not valid_predictions.empty:
        absolute_error = (valid_predictions["predicted_hr_bpm"] - valid_predictions["hr"]).abs()
        # MAE (средняя абсолютная ошибка)
        mean_absolute_error = float(absolute_error.mean())
        # (RMSE) средняя квадратичная ошибка
        root_mean_squared_error = float(np.sqrt(((valid_predictions["predicted_hr_bpm"] - valid_predictions["hr"]) ** 2).mean()))
        print(f"===== количество окон с валидными предсказаниями {len(valid_predictions)} количество всех предсказанных {len(predictions)}")
        print(f"===== MAE {mean_absolute_error:.3f}")
        print(f"===== RMSE {root_mean_squared_error:.3f}")
    print(f"===== сохранено в {output_path}")
    return predictions

if __name__ == "__main__":
    windows_csv_path = os.path.join(DATA_PROCESSED_DIR, "windows_resampled.csv")
    run_peak_baseline(windows_csv_path, 25)
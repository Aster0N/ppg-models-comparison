from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from config import DATA_PROCESSED_DIR, DATASET_DIR, RESULTS_DIR

# Polar phoneTimestamp опережает общую шкалу на 9 часов
# Значение взять из Window_Segment._adjust_timestamps
POLAR_OFFSET_MS = 32_400_000

WINDOW_SIZE_S = 10
WINDOW_STEP_S = 2

# RESAMPLE_TOLERANCE - допуск равномерности от целевого периода (для ресемплинга)
# Если каждый интервал между отсчётами отличается от 1000/target_sampling_rate не более
# чем на RESAMPLE_TOLERANCE * период, шаг считается равномерным
RESAMPLE_TOLERANCE = 0.1

# RESAMPLE_MIN_SPAN - минимальная доля длительности окна, которую должны
# покрывать реальные метки времени, чтобы ресемплинг был осмысленным.
# Ниже порога окно не ресемплируется (копируется сырым)
RESAMPLE_MIN_SPAN = 0.9


class ParticipantDataComputing:
    def __init__(self, dataset_dir: str):
        self.dataset_dir = os.path.abspath(dataset_dir)

    def _read(self, participant: str, *path_parts: str, cols: list):
        """
        Возвращает данные участников по конкретным .csv файлам
        переданным через *path_parts
        из конкретных колонок cols
        """
        path = os.path.join(self.dataset_dir, participant, *path_parts)
        if not os.path.isfile(path):
            return None
        return pd.read_csv(path, usecols=cols)

    def load_ppg(self, participant: str):
        """Получает PPG данные с GalaxyWatch (timestamp, ppg)"""
        return self._read(participant, "GalaxyWatch", "PPG.csv", cols=["timestamp", "ppg"])

    def load_reference(self, participant: str):
        """получает ЧСС с PolarH10 (phoneTimestamp, hr)"""
        return self._read(participant, "PolarH10", "HR.csv", cols=["phoneTimestamp", "hr"])

    def load_participant(self, participant: str) -> dict:
        """Возвращает набор данных из GalaxyWatch (PPG и референсное значение)"""
        participants_data = {
            "ppg": self.load_ppg(participant), 
            "reference": self.load_reference(participant),
        }
        return participants_data
    
    @staticmethod
    def print_summary(title: str, data) -> None:
        if data is None:
            print(f"{title}: нет данных")
            return
        print(f"{title}: строк={len(data)}")
        print(data.head())

    def unify_timestamp(self, data):
        """Приводит метку времени к единой форме
        - Polar HR.csv[phoneTimestamp] timestamp = phoneTimestamp - 32400000
        - Galaxy без изменений
        """
        if data is None:
            return None
        data = data.copy()
        if "phoneTimestamp" in data.columns:
            data["timestamp"] = data["phoneTimestamp"] - POLAR_OFFSET_MS
            data = data.drop(columns=["phoneTimestamp"])
        return data

    def align_timestamps(self, participant: str) -> dict:
        """Выравнивает PPG (Galaxy) и HR (Polar) по timestamp"""
        loaded = self.load_participant(participant)
        return {
            "ppg": self.unify_timestamp(loaded["ppg"]),
            "reference": self.unify_timestamp(loaded["reference"]),
        }

    @staticmethod
    def describe_time(title: str, data) -> None:
        """Печатает диапазон времени и продолжительность"""
        if data is None or data.empty:
            print(f"{title}: нет данных")
            return
        ts = data["timestamp"]
        interval_ms = ts.diff().dropna()
        median_interval_ms = float(interval_ms[interval_ms > 0].median()) if (interval_ms > 0).any() else float("nan")
        print(f"{title}: строк={len(data)}")
        print(f"  диапазон: {int(ts.iloc[0])} .. {int(ts.iloc[-1])} мс"
              f" ({(ts.iloc[-1] - ts.iloc[0]) / 1000:.1f} с)")
        print(f"  шаг ≈ {median_interval_ms:.1f} мс")

    def detect_sampling_rate(self, timestamps) -> float:
        """Определяет частоту дискретизации по временным меткам"""
        ts = np.sort(np.asarray(timestamps, dtype=np.int64))
        # interval_ms - интервал между отсчётами в миллисекундах 
        interval_ms = np.diff(ts)
        interval_ms = interval_ms[interval_ms > 0]
        if len(interval_ms) == 0:
            return float("nan")
        return 1000.0 / float(np.median(interval_ms))

    def _resample_if_needed(self, timestamps, values, start: int, end: int,
                            target_sampling_rate: float):
        """Ресемплирование окна

        Возвращает:
        - массив значений
        - None - если окно уже равномерное (тогда копируются сырые значения) или (количество отсчётов < 2)
        """
        ts = np.asarray(timestamps)
        if len(ts) < 2:
            return None
        order = np.argsort(ts)
        ts = ts[order]
        values = np.asarray(values, dtype=float)[order]

        sampling_rate = self.detect_sampling_rate(ts)
        if not np.isfinite(sampling_rate):
            return None

        window_ms = end - start
        
        if (ts[-1] - ts[0]) < RESAMPLE_MIN_SPAN * window_ms:
            return None

        # target_sampling_rate задана в Гц (отсчётов/с), время - в мс, поэтому период
        # равномерной сетки равен 1000 / target_sampling_rate (мс между отсчётами)
        period_ms = 1000.0 / target_sampling_rate
        expected_count = int(round(window_ms / period_ms))
        interval_ms = np.diff(ts)
        interval_ms = interval_ms[interval_ms > 0]
        is_uniform = (
            len(ts) == expected_count
            and bool(np.all(np.abs(interval_ms - period_ms) <= RESAMPLE_TOLERANCE * period_ms))
        )
        same_sampling_rate = abs(sampling_rate - target_sampling_rate) <= RESAMPLE_TOLERANCE * target_sampling_rate
        if is_uniform and same_sampling_rate:
            return None

        # Равномерная сетка: start, start + period, start + 2*period, ... < end.
        # np.interp линейно интерполирует значения между реальными метками.
        grid = np.arange(start, end, period_ms)
        if len(grid) == 0:
            return None
        return np.interp(grid, ts, values)

    def create_windows(self, participant: str, window_size_s: int = WINDOW_SIZE_S,
                       step_s: int = WINDOW_STEP_S, doResample: bool = False,
                       target_sampling_rate: float = 25.0):
        """Нарезает выровненный PPG участника на окна

        - doResample = True - дополнительно строит окна на равномерной
        сетке target_sampling_rate (Гц), ресемплируя только те окна, где это необходимо.
        - target_sampling_rate - целевая частота дискретизации для ресемплинга (Гц).
        - результирующие данные ppg склеиваются через ';'
        - возвращает (raw_df, resampled_df) при doResample=True, иначе raw_df.
        """
        aligned = self.align_timestamps(participant)
        ppg = aligned["ppg"]
        reference = aligned["reference"]
        if ppg is None or ppg.empty or reference is None or reference.empty:
            return (None, None) if doResample else None

        window_ms = window_size_s * 1000
        step_ms = step_s * 1000

        ts = ppg["timestamp"].to_numpy()
        values = ppg["ppg"].to_numpy()

        ref = reference.sort_values("timestamp")
        ref_ts = ref["timestamp"].to_numpy()
        ref_hr = ref["hr"].to_numpy()

        rows = []
        resampled_rows = []
        window_number = 1
        start = int(ts[0])
        last_start = int(ts[-1]) - window_ms
        while start <= last_start:
            end = start + window_ms
            mask = (ts >= start) & (ts <= end)
            samples = values[mask]
            window_ts = ts[mask]

            ref_slice_start = np.searchsorted(ref_ts, start, side="left")
            ref_slice_end = np.searchsorted(ref_ts, end, side="right")
            hr_values = ref_hr[ref_slice_start:ref_slice_end]

            if len(samples) > 0 and len(hr_values) > 1:
                row = {
                    "participant_id": int(participant[1:]),
                    "windowNumber": window_number,
                    "startTime": start,
                    "endTime": end,
                    "nSamples": len(samples),
                    "nRefSamples": len(hr_values),
                    "hr": float(np.median(hr_values)),
                    "ppg": ";".join(map(str, samples)),
                }
                rows.append(row)
                if doResample:
                    resampled = self._resample_if_needed(window_ts, samples, start, end, target_sampling_rate)
                    resampled_row = dict(row)
                    if resampled is not None:
                        # nSamples - число значений на сетке
                        resampled_row["nSamples"] = len(resampled)
                        resampled_row["ppg"] = ";".join(map(str, resampled))
                    # eсли ресемплинг не нужен/невозможен - копируем сырые значения
                    resampled_rows.append(resampled_row)
                window_number += 1
            start += step_ms

        raw_df = pd.DataFrame(rows)
        if not doResample:
            return raw_df
        return raw_df, pd.DataFrame(resampled_rows)

    def run_windows(self, participants: list | None = None, window_size_s: int = WINDOW_SIZE_S,
                    step_s: int = WINDOW_STEP_S, doResample: bool = False,
                    target_sampling_rate: float = 25.0):
        """Нарезка на окна, запись в windows.csv
        При doResample=True дополнительно сохраняет windows_resampled.csv
        """
        if participants is None:
            participants = self.participants()
        raw_frames = []
        resampled_frames = []
        for participant in participants:
            result = self.create_windows(participant, window_size_s, step_s, doResample, target_sampling_rate)
            if result is None:
                continue
            if doResample:
                raw_windows, resampled_windows = result
            else:
                raw_windows, resampled_windows = result, None
            if raw_windows is not None and not raw_windows.empty:
                raw_frames.append(raw_windows)
            if resampled_windows is not None and not resampled_windows.empty:
                resampled_frames.append(resampled_windows)
        if not raw_frames:
            print("Окна не сформированы")
            return None

        os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
        output_path = os.path.join(DATA_PROCESSED_DIR, "windows.csv")
        all_windows = pd.concat(raw_frames, ignore_index=True)
        all_windows.to_csv(output_path, index=False)
        print(f"===== окна сохранены ({output_path}) =====")
        print(f"===== окон {len(all_windows)} участников {all_windows['participant_id'].nunique()} =====")

        if doResample and resampled_frames:
            resampled_path = os.path.join(DATA_PROCESSED_DIR, "windows_resampled.csv")
            all_resampled = pd.concat(resampled_frames, ignore_index=True)
            all_resampled.to_csv(resampled_path, index=False)
            print(f"===== ресемплированные окна сохранены ({resampled_path}) =====")
            print(f"===== окон {len(all_resampled)} частота {target_sampling_rate}Гц ===== ")

        return all_windows

    @staticmethod
    def build_summary(participants: list, data: dict, aligned: bool) -> pd.DataFrame:
        """Возвращает сводку по участникам: наличие, число строк, диапазоны и пересечение интервалов.
        При передаче выровненных меток также возвращает области их пересечения."""
        rows = []
        for participant in participants:
            ppg = data[participant]["ppg"]
            reference = data[participant]["reference"]
            row = {
                "participant_id": participant,
                "has_ppg": ppg is not None and not ppg.empty,
                "has_reference": reference is not None and not reference.empty,
            }
            for name, frame in (("ppg", ppg), ("ref", reference)):
                if frame is None or frame.empty:
                    row[f"{name}_rows"] = 0
                    row[f"{name}_start"] = None
                    row[f"{name}_end"] = None
                    continue
                time_col = "timestamp" if "timestamp" in frame.columns else "phoneTimestamp"
                ts = frame[time_col]
                row[f"{name}_rows"] = len(frame)
                row[f"{name}_start"] = int(ts.iloc[0])
                row[f"{name}_end"] = int(ts.iloc[-1])
            if aligned and row["has_ppg"] and row["has_reference"]:
                row["overlap_start"] = max(row["ppg_start"], row["ref_start"])
                row["overlap_end"] = min(row["ppg_end"], row["ref_end"])
                row["overlap_s"] = max(0.0, (row["overlap_end"] - row["overlap_start"]) / 1000)
            rows.append(row)
        summary = pd.DataFrame(rows)
        for col in ("ppg_start", "ppg_end", "ref_start", "ref_end", "overlap_start", "overlap_end"):
            if col in summary.columns:
                summary[col] = summary[col].astype("Int64")
        return summary

    def run_alignment(self, participants: list | None = None) -> dict:
        """Сохраняет сводку (в results/timestamps/participant_ppg_hr_timestamps_alignment.csv) 
				по временным меткам выровненных значений (ppg и reference)"""
        if participants is None:
            participants = self.participants()
        self.aligned = {participant: self.align_timestamps(participant) for participant in participants}
        # for participant in participants:
        #     aligned = self.aligned[participant]
            # print(f"===== {participant} =====")
            # self.describe_time("PPG      ", aligned["ppg"])
            # self.describe_time("Reference", aligned["reference"])
        os.makedirs(RESULTS_DIR, exist_ok=True)
        summary_path = os.path.join(os.path.join(RESULTS_DIR, "timestamps"), "participant_ppg_hr_timestamps_alignment.csv")
        self.build_summary(participants, self.aligned, aligned=True).to_csv(summary_path, index=False)
        print(f"===== временные метки выравнены =====")
        return self.aligned

    def participants(self) -> list:
        return sorted(
            participant_dir for participant_dir in os.listdir(self.dataset_dir)
            if participant_dir.startswith("P") and os.path.isdir(os.path.join(self.dataset_dir, participant_dir))
        )

    def run(self, participants: list | None = None) -> dict:
        """Сохраняет сводку (в results/timestamps/participant_ppg_hr_timestamps.csv) 
        по временным меткам <u>не</u>выровненных значений (ppg и reference)"""
        if participants is None:
            participants = self.participants()
        self.loaded = {participant: self.load_participant(participant) for participant in participants}
        # for participant in participants:
        #     loaded = self.loaded[participant]
            # print(f"===== {participant} =====")
            # self.print_summary("PPG      ", loaded["ppg"])
            # self.print_summary("Reference", loaded["reference"])
        os.makedirs(os.path.join(RESULTS_DIR, "timestamps"), exist_ok=True)
        summary_path = os.path.join(os.path.join(RESULTS_DIR, "timestamps"), "participant_ppg_hr_timestamps.csv")
        self.build_summary(participants, self.loaded, aligned=False).to_csv(summary_path, index=False)
        print(f"===== временные метки загружены =====")
        return self.loaded


if __name__ == "__main__":
    participant_comp = ParticipantDataComputing(DATASET_DIR)
    participant_comp.run()
    participant_comp.run_alignment()
    participant_comp.run_windows(doResample=True)
    
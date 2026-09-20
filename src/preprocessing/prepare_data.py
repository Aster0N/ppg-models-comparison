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


class ParticipantDataComputing:
    def __init__(self, dataset_dir: str):
        self.dataset_dir = os.path.abspath(dataset_dir)

    def _read(self, participant: str, *path_parts: str, cols: list):
        """
        Получает данные участников из GalaxyPPG. 
        по конкретным файлам path_parts,
        по конкретным колонкам cols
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
        dt = ts.diff().dropna()
        median_dt = float(dt[dt > 0].median()) if (dt > 0).any() else float("nan")
        print(f"{title}: строк={len(data)}")
        print(f"  диапазон: {int(ts.iloc[0])} .. {int(ts.iloc[-1])} мс"
              f" ({(ts.iloc[-1] - ts.iloc[0]) / 1000:.1f} с)")
        print(f"  шаг ≈ {median_dt:.1f} мс")

    def create_windows(self, participant: str, window_size_s: int = WINDOW_SIZE_S,
                       step_s: int = WINDOW_STEP_S):
        """Нарезает выровненный PPG участника на окна

        participant_id, windowNumber, startTime, endTime, nSamples, ppg
        (ppg — отсчёты, склеенные через ';')
        """
        aligned = self.align_timestamps(participant)
        ppg = aligned["ppg"]
        reference = aligned["reference"]
        if ppg is None or ppg.empty or reference is None or reference.empty:
            return None

        window_ms = window_size_s * 1000
        step_ms = step_s * 1000

        ts = ppg["timestamp"].to_numpy()
        values = ppg["ppg"].to_numpy()

        ref = reference.sort_values("timestamp")
        ref_ts = ref["timestamp"].to_numpy()
        ref_hr = ref["hr"].to_numpy()

        rows = []
        window_number = 1
        start = int(ts[0])
        last_start = int(ts[-1]) - window_ms
        while start <= last_start:
            end = start + window_ms
            samples = values[(ts >= start) & (ts <= end)]

            ref_slice_start = np.searchsorted(ref_ts, start, side="left")
            ref_slice_end = np.searchsorted(ref_ts, end, side="right")
            hr_values = ref_hr[ref_slice_start:ref_slice_end]

            if len(samples) > 0 and len(hr_values) > 1:
                rows.append({
                    "participant_id": int(participant[1:]),
                    "windowNumber": window_number,
                    "startTime": start,
                    "endTime": end,
                    "nSamples": len(samples),
                    "nRefSamples": len(hr_values),
                    "hr": float(np.median(hr_values)),
                    "ppg": ";".join(map(str, samples)),
                })
                window_number += 1
            start += step_ms

        return pd.DataFrame(rows)

    def run_windows(self, participants: list | None = None, window_size_s: int = WINDOW_SIZE_S,
                    step_s: int = WINDOW_STEP_S):
        """Нарезка на окна, запись в windows.csv"""
        if participants is None:
            participants = self.participants()
        frames = []
        for participant in participants:
            windows = self.create_windows(participant, window_size_s, step_s)
            if windows is not None and not windows.empty:
                frames.append(windows)
        if not frames:
            print("Окна не сформированы")
            return None

        all_windows = pd.concat(frames, ignore_index=True)
        os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
        output_path = os.path.join(DATA_PROCESSED_DIR, "windows.csv")
        all_windows.to_csv(output_path, index=False)
        print(f"Окна сохранены: {output_path} (окон={len(all_windows)}, "
              f"участников={all_windows['participant_id'].nunique()})")
        return all_windows

    @staticmethod
    def build_summary(participants: list, data: dict, aligned: bool) -> pd.DataFrame:
        """Сводка по участникам: наличие, число строк, диапазоны и пересечение интервалов."""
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
        """Выравнивает, печатает диагностику и сохраняет сводку по участникам"""
        if participants is None:
            participants = self.participants()
        self.aligned = {participant: self.align_timestamps(participant) for participant in participants}
        for participant in participants:
            aligned = self.aligned[participant]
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
        """Загружает, печатает данные по участникам и сохраняет сводку"""
        if participants is None:
            participants = self.participants()
        self.loaded = {participant: self.load_participant(participant) for participant in participants}
        for participant in participants:
            loaded = self.loaded[participant]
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
    participant_comp.run_windows()
    
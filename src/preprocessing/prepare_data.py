from __future__ import annotations

import os
import sys

import pandas as pd

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from config import DATASET_DIR

# Polar phoneTimestamp опережает общую шкалу на 9 часов
# Значение взять из Window_Segment._adjust_timestamps
POLAR_OFFSET_MS = 32_400_000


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

    def _unify_timestamp(self, data):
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
            "ppg": self._unify_timestamp(loaded["ppg"]),
            "reference": self._unify_timestamp(loaded["reference"]),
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

    def run_alignment(self, participants: list | None = None) -> dict:
        """Выравнивает и печатает диагностику по участникам"""
        if participants is None:
            participants = self.participants()
        for participant in participants:
            aligned = self.align_timestamps(participant)
            print(f"===== {participant} =====")
            self.describe_time("PPG      ", aligned["ppg"])
            self.describe_time("Reference", aligned["reference"])
            print()
        return aligned

    def participants(self) -> list:
        return sorted(
            participant_dir for participant_dir in os.listdir(self.dataset_dir)
            if participant_dir.startswith("P") and os.path.isdir(os.path.join(self.dataset_dir, participant_dir))
        )

    def run(self, participants: list | None = None) -> None:
        """Загружает и печатает данные по участникам (по умолчанию — все)."""
        if participants is None:
            participants = self.participants()
        for participant in participants:
            loaded = self.load_participant(participant)
            print(f"===== {participant} =====")
            self.print_summary("PPG      ", loaded["ppg"])
            self.print_summary("Reference", loaded["reference"])
            print()


if __name__ == "__main__":
    participant_comp = ParticipantDataComputing(DATASET_DIR)
    # participant_comp.run()
    participant_comp.run_alignment()
    
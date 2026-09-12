from __future__ import annotations

import os
import sys

import pandas as pd

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from config import DATASET_DIR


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

    def participants(self) -> list:
        """Список папок участников (P01...P24)."""
        return sorted(
            d for d in os.listdir(self.dataset_dir)
            if d.startswith("P") and os.path.isdir(os.path.join(self.dataset_dir, d))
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
    ParticipantDataComputing(DATASET_DIR).run()
    
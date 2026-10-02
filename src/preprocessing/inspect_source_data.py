from __future__ import annotations

import os
import sys

import pandas as pd

# src/ добавляется в путь поиска модулей, чтобы импортировать config.py
_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from config import DATASET_DIR, RESULTS_DIR


class GalaxyPPGInspector:
    def __init__(self, dataset_dir: str, nrows: int = 1000):
        self.dataset_dir = os.path.abspath(dataset_dir)
        self.nrows = nrows

    def participants(self) -> list:
        """Возвращает список папок участников формата P№№"""
        return sorted(
            participant_dir for participant_dir in os.listdir(self.dataset_dir)
            if participant_dir.startswith("P") and os.path.isdir(os.path.join(self.dataset_dir, participant_dir))
        )

    def get_files_list(self, participant: str) -> list:
        """Возвращает список всех вложенных .csv файлов"""
        base = os.path.join(self.dataset_dir, participant)
        found = []
        for curr_dir, _, files in os.walk(base):
            for name in files:
                if name.lower().endswith(".csv"):
                    relative_path = os.path.relpath(os.path.join(curr_dir, name), base)
                    found.append(relative_path.replace("\\", "/"))
        return sorted(found)

    def get_fields_dtype(self, path: str) -> dict:
        """Возвращает dict с названием колонки и типом данных"""
        head = pd.read_csv(path, nrows=self.nrows)
        return {col: str(dtype) for col, dtype in head.dtypes.items()}

    def inspect_dir(self) -> pd.DataFrame:
        """Возвращает DF со строками формата {"participant": P№№, "file": [.csv files]}"""
        rows = []
        for participant in self.participants():
            for file in self.get_files_list(participant):
                rows.append({"participant": participant, "file": file})
        return pd.DataFrame(rows)

    def schemas(self) -> pd.DataFrame:
        """Возвращает уникальный набор полей с их типами данных"""
        rows = []
        seen = set()
        for participant in self.participants():
            for file in self.get_files_list(participant):
                if file in seen:
                    continue
                seen.add(file)
                path = os.path.join(self.dataset_dir, participant, file)
                for field, dtype in self.get_fields_dtype(path).items():
                    rows.append({"file": file, "field": field, "dtype": dtype})
        return pd.DataFrame(rows)


def main():
    inspector = GalaxyPPGInspector(DATASET_DIR)

    dataset_files = inspector.inspect_dir()
    schemas = inspector.schemas()

    print("Файлы по участникам:")
    print(dataset_files.to_string(index=False))
    print("\nПоля и типы данных по типам файлов:")
    print(schemas.to_string(index=False))
    
    os.makedirs(os.path.join(RESULTS_DIR, "galaxyPPG_inspection"), exist_ok=True)
    dataset_files.to_csv(os.path.join(RESULTS_DIR, "galaxyPPG_inspection", "source_file_inspection.csv"), index=False)
    schemas.to_csv(os.path.join(RESULTS_DIR, "galaxyPPG_inspection", "source_file_schemas.csv"), index=False)
    print(f"\nСохранено в {RESULTS_DIR}")

if __name__ == "__main__":
    main()

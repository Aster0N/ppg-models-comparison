import os

# src/
_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
SRC_DIR = _HERE

# GalaxyPPG dataset
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data_raw")
DATASET_DIR = os.path.join(DATA_RAW_DIR, "Dataset")

# Results
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data_processed")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Notebooks
NOTEBOOKS_DIR = os.path.join(PROJECT_ROOT, "notebooks")

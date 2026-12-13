from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUTTERFLY_MODEL = ROOT / "best_model_butterfly.keras"
BUTTERFLY_TRAIN_CSV = ROOT / "butterfly-dataset" / "Training_set.csv"
BUTTERFLY_TRAIN_DIR = ROOT / "butterfly-dataset" / "train"
NOTEBOOK = ROOT / "Assignment_CNN_Butterfly_ Classification.ipynb"

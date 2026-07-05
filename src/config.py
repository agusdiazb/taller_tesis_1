"""Configuración central del proyecto."""
from pathlib import Path

# Raíz del proyecto (taller_tesis_1/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

RANDOM_STATE = 42
TEST_SIZE = 0.30  # 70/30 estratificado (E2 / Antonio et al., 2017)
CV_FOLDS = 10

# Presupuesto de tuning (Optuna)
OPTUNA_TRIALS = {
    "lr": 25,
    "rf": 60,
    "xgb": 80,
}

# Semillas para ensamble robusto en test (RF/XGB)
ENSEMBLE_SEEDS = [100003, 100019, 100043, 100049, 999959, 999961, 999979, 999983]

# Archivos del pipeline
FE_CSV = DATA_PROCESSED_DIR / "hotel_reservations_fe.csv"
TRAIN_CSV = DATA_PROCESSED_DIR / "train.fe.csv"
TEST_CSV = DATA_PROCESSED_DIR / "test.fe.csv"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"

KAGGLE_DATASET = "ahsan81/hotel-reservations-classification-dataset"

TARGET_COL = "booking_status"
TARGET_POSITIVE = "Canceled"

# Bins de lead_time (mismos que el notebook EDA, §9)
LEAD_TIME_BINS = [-1, 7, 30, 90, 180, 365, 444]  # 444 = max del dataset + 1
LEAD_TIME_LABELS = ["0-7", "8-30", "31-90", "91-180", "181-365", "365+"]

# Meses de temporada alta (notebook §15)
HIGH_SEASON_MONTHS = {6, 7, 8, 12}

# Umbral de lead_time para la interacción Online×AntelacionAlta (EDA §18)
HIGH_LEADTIME_THRESHOLD = 180

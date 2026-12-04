"""Central configuration for SMART LULC Classification System."""

from pathlib import Path
import torch

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EUROSAT_DIR = RAW_DATA_DIR / "EuroSAT_RGB"

MODELS_DIR = PROJECT_ROOT / "models"
CNN_MODEL_DIR = MODELS_DIR / "cnn"
MOBILENET_MODEL_DIR = MODELS_DIR / "mobilenetv2"

RESULTS_DIR = PROJECT_ROOT / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
METRICS_DIR = RESULTS_DIR / "metrics"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
ASSETS_DIR = PROJECT_ROOT / "assets"

# Official EuroSAT RGB dataset source (Zenodo / DFKI)
EUROSAT_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
EUROSAT_FALLBACK_URL = "https://madm.dfki.de/files/sentinel/EuroSAT.zip"
EUROSAT_ZIP_NAME = "EuroSAT_RGB.zip"

# Official 10 EuroSAT classes (alphabetical, matching ImageFolder)
EUROSAT_CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]
NUM_CLASSES = len(EUROSAT_CLASSES)

# Reproducibility & splits
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Image & training defaults (optimized for 16GB RAM Windows CPU/GPU)
IMAGE_SIZE = 64           # Native EuroSAT RGB 64x64 resolution for fast, accurate CPU/GPU training
MOBILENET_IMAGE_SIZE = 64
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEFAULT_BATCH_SIZE = 32
NUM_WORKERS = 0           # Conservative on Windows to avoid multiprocessing overhead
DEFAULT_NUM_WORKERS = NUM_WORKERS
DEFAULT_EPOCHS_CNN = 15
CNN_DEFAULT_EPOCHS = 12
DEFAULT_EPOCHS_MOBILENET = 12
MOBILENET_HEAD_EPOCHS = 5
MOBILENET_FINETUNE_EPOCHS = 5
EARLY_STOPPING_PATIENCE = 4

# Hardware detection
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Checkpoint paths
CNN_CHECKPOINT_PATH = CNN_MODEL_DIR / "best_cnn.pth"
MOBILENET_CHECKPOINT_PATH = MOBILENET_MODEL_DIR / "best_mobilenetv2.pth"
METRICS_JSON_PATH = METRICS_DIR / "metrics.json"
CLASSIFICATION_REPORT_PATH = METRICS_DIR / "classification_report.json"

# Project metadata
PROJECT_TITLE = "Land Use and Land Cover (LULC) Classification using Machine Learning Analytics"
APP_NAME = "SMART LULC – AI-Powered Land Classification and Explainable Analysis System"
TEAM_MEMBERS = ["Atharva Nevase", "Shreya Naik", "Snehal Pawar"]
PROJECT_GUIDE = "Prof. Venkatesh Shinde"


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for d in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        CNN_MODEL_DIR,
        MOBILENET_MODEL_DIR,
        GRAPHS_DIR,
        METRICS_DIR,
        PREDICTIONS_DIR,
        ASSETS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)

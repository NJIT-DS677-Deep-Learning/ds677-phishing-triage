"""Settings shared by the experiments."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIG = ROOT / "report" / "fig"
for d in (DATA, RESULTS, FIG):
    d.mkdir(parents=True, exist_ok=True)

MODEL_ID = "ealvaradob/bert-finetuned-phishing"
DATASET_ID = "ealvaradob/phishing-dataset"
# None uses the current revision. Record the resolved revision at execution.
# Set to the recorded commit hash if repeating that exact run.
MODEL_REVISION = "fa8fb73a007174c410ab7160d4e4c6e6b8d998d4"
DATASET_REVISION = "55caf9af01ae498d68ff44886ff69a4b165eb54b"
TARGET_RECALL = 0.95
CARD_METRICS = {"accuracy": 0.9717, "precision": 0.9658,
                "recall": 0.9670, "false_positive_rate": 0.0249}

SPLIT_SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
MAX_TEST = 3000       # cap for both validation and test
MAX_TRAIN = 12000
MAX_LEN = 256         # token limit used in this experiment
BATCH_SIZE = 16
KEYWORD_SIZES = (400, 600, 800, 1000, 1200, 1600, 2000)
# Message length is only a proxy for email, not a source label.
MIN_CHARS = 200
PERT_SAMPLE = 500
PERT_SEED = 0
PERT_STRENGTHS = (0.5, 1.0)

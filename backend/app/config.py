from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "configs/forecasting/model_freeze.json"
# Trusted fingerprint published in docs/forecasting_model_freeze.md.
MANIFEST_SHA256 = "5002ef4e57311f8c965d362324f53a2e818eae2419908e8dfa9d193b00383ecd"
METADATA = "data/metr_la/graph_sensor_locations.csv"
VALIDATION = "data/metr_la/processed/validation.npz"
TRAIN = "data/metr_la/processed/train.npz"
SENSOR_COUNT = 207
SCALER = "data/metr_la/processed/sequences/scaler.npz"
API_VERSION = "1.3.0"
FORECAST_CACHE_SIZE = 16

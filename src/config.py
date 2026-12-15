"""
Paths, dataset schema notes, and grid/time settings used to transform
raw GPS probe trajectories into a Traffic Congestion Index (TCI).
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"

RAW_FILENAME = "train.csv"

DATASET_INFO_URL = (
    "https://archive.ics.uci.edu/dataset/339/"
    "taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015"
)

# ---------------------------------------------------------------------------
# Raw dataset schema
# ---------------------------------------------------------------------------
# Porto taxi GPS trajectories, ECML/PKDD 2015 challenge:
#
# TRIP_ID, CALL_TYPE, ORIGIN_CALL, ORIGIN_STAND, TAXI_ID, TIMESTAMP,
# DAY_TYPE, MISSING_DATA, POLYLINE
#
# POLYLINE contains [longitude, latitude] pairs, one per 15-second GPS ping.
# TIMESTAMP is the Unix epoch second when the trip started.
# ---------------------------------------------------------------------------

GPS_PING_INTERVAL_SECONDS = 15

# ---------------------------------------------------------------------------
# Porto geographical boundaries
# ---------------------------------------------------------------------------

PORTO_MIN_LAT, PORTO_MAX_LAT = 41.0, 41.3
PORTO_MIN_LON, PORTO_MAX_LON = -8.8, -8.4

# ---------------------------------------------------------------------------
# Spatial and temporal aggregation
# ---------------------------------------------------------------------------

# Approximately 2.2 km x 1.7 km per cell at Porto's latitude.
GRID_CELL_SIZE_DEG = 0.02

TIME_BIN_MINUTES = 15

MAX_PLAUSIBLE_SPEED_KMH = 130.0

MIN_OBSERVATIONS_PER_BIN = 5
MIN_TOTAL_OBSERVATIONS_PER_CELL = 500

# ---------------------------------------------------------------------------
# Traffic Congestion Index
# ---------------------------------------------------------------------------
#
# TCI = 1 - (mean_speed / free_flow_speed)
#
# The result is clipped to [0, 1].
#
# The free-flow speed is the cell-specific 95th percentile calculated
# using training-period observations only.
#
# TCI close to 0 = relatively free-flowing traffic.
# TCI close to 1 = severe congestion.
# ---------------------------------------------------------------------------

FREE_FLOW_PERCENTILE = 0.95

# ---------------------------------------------------------------------------
# Chronological splitting and forecasting
# ---------------------------------------------------------------------------

# The experimental pipeline compares:
# 8 steps  = 2 hours of historical information
# 16 steps = 4 hours of historical information
# 24 steps = 6 hours of historical information
#
# Each time step represents 15 minutes.
# Forecast horizon = 2 steps = 30 minutes.

INPUT_WINDOW_STEPS = 8

FORECAST_HORIZON_STEPS = 2

TRAIN_FRACTION = 0.7
VAL_FRACTION = 0.1

MAX_CELLS = None

# ---------------------------------------------------------------------------
# Model and training configuration
# ---------------------------------------------------------------------------

HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2

BATCH_SIZE = 256

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

NUM_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 6

RANDOM_SEED = 42

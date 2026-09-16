"""
Turn raw Porto taxi GPS trajectories into a Traffic Congestion Index (TCI)
time series per grid cell, then build sliding-window sequences for LSTM
forecasting.

Processes the raw CSV in chunks (it's normally ~1.7M rows with a full GPS
polyline per row) and accumulates per-(grid cell, time bin) speed sums
incrementally, rather than ever materializing every individual GPS-to-GPS
hop as its own DataFrame row — that would be tens of millions of rows for
the full dataset.

Usage:
    python -m src.data.preprocess --input data/raw/train.csv --output data/processed
"""

import argparse
import ast
import logging
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def parse_polyline(polyline_str: str):
    """POLYLINE is a JSON-style string: "[[lon,lat],[lon,lat],...]" """
    if not polyline_str or polyline_str == "[]":
        return []
    try:
        return ast.literal_eval(polyline_str)
    except (ValueError, SyntaxError):
        return []


def grid_cell_index(lat: float, lon: float):
    row = int((lat - config.PORTO_MIN_LAT) / config.GRID_CELL_SIZE_DEG)
    col = int((lon - config.PORTO_MIN_LON) / config.GRID_CELL_SIZE_DEG)
    return row, col


def time_bin_index(timestamp: int) -> int:
    return int(timestamp // (config.TIME_BIN_MINUTES * 60))


def in_porto_bounds(lat: float, lon: float) -> bool:
    return (
        config.PORTO_MIN_LAT <= lat <= config.PORTO_MAX_LAT
        and config.PORTO_MIN_LON <= lon <= config.PORTO_MAX_LON
    )


def accumulate_trip(row, accumulator: dict):
    """
    For one trip, compute speed for each consecutive GPS-ping pair and add
    it to accumulator[(cell_row, cell_col, time_bin)] = [sum_speed, count].
    """
    if row.get("MISSING_DATA") in (True, "True", "true"):
        return
    points = parse_polyline(row["POLYLINE"])
    if len(points) < 2:
        return

    start_ts = int(row["TIMESTAMP"])
    for i in range(len(points) - 1):
        lon1, lat1 = points[i]
        lon2, lat2 = points[i + 1]
        if not (in_porto_bounds(lat1, lon1) and in_porto_bounds(lat2, lon2)):
            continue

        dist_km = haversine_km(lat1, lon1, lat2, lon2)
        speed_kmh = dist_km / (config.GPS_PING_INTERVAL_SECONDS / 3600.0)
        if speed_kmh > config.MAX_PLAUSIBLE_SPEED_KMH:
            continue  # GPS noise, not a real speed

        hop_ts = start_ts + i * config.GPS_PING_INTERVAL_SECONDS
        mid_lat, mid_lon = (lat1 + lat2) / 2, (lon1 + lon2) / 2
        cell = grid_cell_index(mid_lat, mid_lon)
        tbin = time_bin_index(hop_ts)

        key = (cell[0], cell[1], tbin)
        entry = accumulator.setdefault(key, [0.0, 0])
        entry[0] += speed_kmh
        entry[1] += 1


def build_accumulator(csv_path: Path, chunksize: int = 20000) -> dict:
    accumulator: dict = {}
    n_trips = 0
    for chunk in pd.read_csv(csv_path, chunksize=chunksize):
        for _, row in chunk.iterrows():
            accumulate_trip(row, accumulator)
        n_trips += len(chunk)
        logger.info("Processed %d trips so far (%d grid-cell/time-bin buckets)",
                    n_trips, len(accumulator))
    return accumulator


def accumulator_to_long_df(accumulator: dict) -> pd.DataFrame:
    records = [
        {"cell_row": k[0], "cell_col": k[1], "time_bin": k[2],
         "mean_speed_kmh": v[0] / v[1], "n_obs": v[1]}
        for k, v in accumulator.items()
    ]
    return pd.DataFrame.from_records(records)


def filter_active_cells(long_df: pd.DataFrame) -> pd.DataFrame:
    totals = long_df.groupby(["cell_row", "cell_col"])["n_obs"].sum()
    active_cells = totals[totals >= config.MIN_TOTAL_OBSERVATIONS_PER_CELL].index
    long_df = long_df.set_index(["cell_row", "cell_col"])
    long_df = long_df.loc[long_df.index.isin(active_cells)].reset_index()
    return long_df


def build_speed_matrix(long_df: pd.DataFrame) -> pd.DataFrame:
    """Rows = time bins, columns = cell ids ('row_col' strings)."""
    long_df = long_df.copy()
    long_df["cell_id"] = long_df["cell_row"].astype(str) + "_" + long_df["cell_col"].astype(str)
    # zero out low-confidence bins before pivoting
    long_df.loc[long_df["n_obs"] < config.MIN_OBSERVATIONS_PER_BIN, "mean_speed_kmh"] = np.nan
    matrix = long_df.pivot_table(
        index="time_bin", columns="cell_id", values="mean_speed_kmh", aggfunc="mean"
    )
    matrix = matrix.sort_index()
    full_index = range(int(matrix.index.min()), int(matrix.index.max()) + 1)
    matrix = matrix.reindex(full_index)
    matrix = matrix.ffill().bfill()
    return matrix


def speed_to_tci(speed_matrix: pd.DataFrame) -> pd.DataFrame:
    free_flow = speed_matrix.quantile(config.FREE_FLOW_PERCENTILE, axis=0)
    tci = 1.0 - speed_matrix.div(free_flow, axis=1)
    return tci.clip(lower=0.0, upper=1.0)


def select_cells(tci_df: pd.DataFrame) -> pd.DataFrame:
    if config.MAX_CELLS is not None:
        return tci_df.iloc[:, : config.MAX_CELLS]
    return tci_df


def build_windows(series: np.ndarray, input_steps: int, horizon: int):
    X, y = [], []
    n = len(series)
    for start in range(0, n - input_steps - horizon + 1):
        X.append(series[start : start + input_steps])
        y.append(series[start + input_steps + horizon - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def chronological_split(n_rows: int):
    train_end = int(n_rows * config.TRAIN_FRACTION)
    val_end = train_end + int(n_rows * config.VAL_FRACTION)
    return train_end, val_end


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=config.DATA_RAW_DIR / config.RAW_FILENAME)
    parser.add_argument("--output", type=Path, default=config.DATA_PROCESSED_DIR)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    logger.info("Reading and aggregating raw GPS trajectories from %s", args.input)
    accumulator = build_accumulator(args.input)
    long_df = accumulator_to_long_df(accumulator)
    logger.info("Raw grid-cell/time-bin buckets: %d", len(long_df))

    long_df = filter_active_cells(long_df)
    n_cells = long_df.groupby(["cell_row", "cell_col"]).ngroups
    logger.info("Cells passing the %d-observation coverage filter: %d",
                config.MIN_TOTAL_OBSERVATIONS_PER_CELL, n_cells)

    speed_matrix = build_speed_matrix(long_df)
    tci_df = speed_to_tci(speed_matrix)
    tci_df = select_cells(tci_df)
    logger.info("TCI matrix: %s (time bins x cells). TCI range: %.3f - %.3f",
                tci_df.shape, tci_df.values.min(), tci_df.values.max())

    train_end, val_end = chronological_split(len(tci_df))

    all_X, all_y, all_split = [], [], []
    for cell in tci_df.columns:
        series = tci_df[cell].to_numpy()
        X, y = build_windows(series, config.INPUT_WINDOW_STEPS, config.FORECAST_HORIZON_STEPS)
        target_indices = np.arange(len(X)) + config.INPUT_WINDOW_STEPS + config.FORECAST_HORIZON_STEPS - 1
        splits = np.where(
            target_indices < train_end, "train",
            np.where(target_indices < val_end, "val", "test"),
        )
        all_X.append(X)
        all_y.append(y)
        all_split.append(splits)

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    split = np.concatenate(all_split, axis=0)

    np.savez_compressed(args.output / "windows.npz", X=X, y=y, split=split)
    logger.info(
        "Wrote %d windows (train=%d val=%d test=%d) to %s",
        len(X), (split == "train").sum(), (split == "val").sum(),
        (split == "test").sum(), args.output / "windows.npz",
    )


if __name__ == "__main__":
    main()

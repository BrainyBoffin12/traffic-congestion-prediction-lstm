import argparse
import ast
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2)**2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2)**2
    return 2 * R * math.asin(math.sqrt(a))


def parse_polyline(value):
    try:
        return ast.literal_eval(value) if value and value != "[]" else []
    except (ValueError, SyntaxError, TypeError):
        return []


def in_bounds(lat, lon):
    return (
        config.PORTO_MIN_LAT <= lat <= config.PORTO_MAX_LAT
        and config.PORTO_MIN_LON <= lon <= config.PORTO_MAX_LON
    )


def grid_cell_index(lat, lon):
    row = int((lat - config.PORTO_MIN_LAT) / config.GRID_CELL_SIZE_DEG)
    col = int((lon - config.PORTO_MIN_LON) / config.GRID_CELL_SIZE_DEG)
    return row, col


def accumulate_trip(row, accumulator):
    if row.get("MISSING_DATA") in (True, "True", "true"):
        return

    points = parse_polyline(row["POLYLINE"])
    if len(points) < 2:
        return

    start_ts = int(row["TIMESTAMP"])

    for i in range(len(points) - 1):
        lon1, lat1 = points[i]
        lon2, lat2 = points[i + 1]

        if not (in_bounds(lat1, lon1) and in_bounds(lat2, lon2)):
            continue

        distance = haversine_km(lat1, lon1, lat2, lon2)
        speed = distance / (
            config.GPS_PING_INTERVAL_SECONDS / 3600
        )

        if speed > config.MAX_PLAUSIBLE_SPEED_KMH:
            continue

        timestamp = start_ts + i * config.GPS_PING_INTERVAL_SECONDS
        cell = grid_cell_index((lat1 + lat2) / 2, (lon1 + lon2) / 2)
        time_bin = timestamp // (config.TIME_BIN_MINUTES * 60)

        key = (cell[0], cell[1], time_bin)
        entry = accumulator.setdefault(key, [0.0, 0])
        entry[0] += speed
        entry[1] += 1


def build_accumulator(csv_path, chunksize=20000):
    accumulator = {}
    total = 0

    for chunk in pd.read_csv(csv_path, chunksize=chunksize):
        for _, row in chunk.iterrows():
            accumulate_trip(row, accumulator)

        total += len(chunk)
        logger.info(
            "Processed %d trips; %d buckets",
            total, len(accumulator)
        )

    return accumulator


def build_long_df(accumulator):
    records = [
        {
            "cell_row": key[0],
            "cell_col": key[1],
            "time_bin": key[2],
            "mean_speed": value[0] / value[1],
            "n_obs": value[1],
        }
        for key, value in accumulator.items()
    ]
    return pd.DataFrame(records)


def build_matrices(long_df):
    long_df = long_df.copy()

    long_df["cell_id"] = (
        long_df["cell_row"].astype(str)
        + "_"
        + long_df["cell_col"].astype(str)
    )

    first_bin = int(long_df["time_bin"].min())
    last_bin = int(long_df["time_bin"].max())

    long_df["time_bin"] -= first_bin

    full_index = range(last_bin - first_bin + 1)

    speed = long_df.pivot_table(
        index="time_bin",
        columns="cell_id",
        values="mean_speed",
        aggfunc="mean"
    ).reindex(full_index)

    counts = long_df.pivot_table(
        index="time_bin",
        columns="cell_id",
        values="n_obs",
        aggfunc="sum"
    ).reindex(full_index)

    speed = speed.reindex(columns=counts.columns)

    speed[counts < config.MIN_OBSERVATIONS_PER_BIN] = np.nan

    return speed, counts


def chronological_split(n_rows):
    train_end = int(n_rows * config.TRAIN_FRACTION)
    val_end = train_end + int(n_rows * config.VAL_FRACTION)
    return train_end, val_end


def prepare_tci(speed, counts, train_end):
    # Select cells using training-period observations only.
    training_counts = counts.iloc[:train_end].sum(axis=0)

    active = training_counts[
        training_counts >= config.MIN_TOTAL_OBSERVATIONS_PER_CELL
    ].index

    speed = speed[active].copy()

    # Keep a mask of genuinely observed speed values.
    observed = speed.notna().to_numpy()

    # Calculate free-flow speed using training observations only.
    free_flow = speed.iloc[:train_end].quantile(
        config.FREE_FLOW_PERCENTILE,
        axis=0
    )

    valid_cells = free_flow[
        free_flow.notna() & (free_flow > 0)
    ].index

    speed = speed[valid_cells]
    observed = speed.notna().to_numpy()
    free_flow = free_flow[valid_cells]

    # Calculate TCI before imputing missing values.
    tci = 1.0 - speed.div(free_flow, axis=1)
    tci = tci.clip(0.0, 1.0)

    # Training-only median imputation. No backward filling.
    training_medians = tci.iloc[:train_end].median(axis=0)

    tci = tci.fillna(training_medians)
    tci = tci.fillna(0.0)

    return (
        tci.to_numpy(dtype=np.float32),
        observed,
        list(valid_cells)
    )


def generate_datasets(tci, observed, train_end, val_end, output):
    window_sizes = (8, 16, 24)
    horizon = config.FORECAST_HORIZON_STEPS
    max_window = max(window_sizes)

    n_times, n_cells = tci.shape

    # Identical target timeline for all experiments.
    target_indices = np.arange(
        max_window + horizon - 1,
        n_times
    )

    datasets = {
        size: {"X": [], "y": [], "split": []}
        for size in window_sizes
    }

    for cell in range(n_cells):
        series = tci[:, cell]

        valid_targets = target_indices[
            observed[target_indices, cell]
        ]

        if len(valid_targets) == 0:
            continue

        split = np.where(
            valid_targets < train_end,
            "train",
            np.where(valid_targets < val_end, "val", "test")
        )

        targets = series[valid_targets]

        for size in window_sizes:
            starts = valid_targets - horizon - size + 1

            windows = sliding_window_view(series, size)
            X = windows[starts]

            datasets[size]["X"].append(X.astype(np.float32))
            datasets[size]["y"].append(targets.astype(np.float32))
            datasets[size]["split"].append(split)

    output.mkdir(parents=True, exist_ok=True)

    for size in window_sizes:
        parts = datasets[size]

        X = np.concatenate(parts["X"], axis=0)
        y = np.concatenate(parts["y"], axis=0)
        split = np.concatenate(parts["split"], axis=0)

        path = output / f"windows_{size}.npz"

        np.savez_compressed(
            path,
            X=X,
            y=y,
            split=split
        )

        logger.info(
            "%d-step dataset: %d samples | train=%d val=%d test=%d",
            size,
            len(X),
            np.sum(split == "train"),
            np.sum(split == "val"),
            np.sum(split == "test")
        )

        logger.info("Saved: %s", path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=config.DATA_RAW_DIR / config.RAW_FILENAME
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=config.DATA_PROCESSED_DIR
    )

    args = parser.parse_args()

    logger.info("Reading raw GPS trajectories...")

    accumulator = build_accumulator(args.input)
    long_df = build_long_df(accumulator)

    logger.info("Raw buckets: %d", len(long_df))

    speed, counts = build_matrices(long_df)

    train_end, val_end = chronological_split(len(speed))

    logger.info(
        "Time bins: %d | train boundary: %d | validation boundary: %d",
        len(speed), train_end, val_end
    )

    tci, observed, cells = prepare_tci(
        speed, counts, train_end
    )

    logger.info(
        "Selected cells: %d | TCI matrix: %s",
        len(cells), tci.shape
    )

    logger.info(
        "Observed values: %d",
        int(observed.sum())
    )

    generate_datasets(
        tci, observed, train_end, val_end, args.output
    )

    logger.info("Preprocessing completed successfully.")


if __name__ == "__main__":
    main()

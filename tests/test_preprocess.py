import math

import numpy as np
import pandas as pd

from src.data.preprocess import (
    build_windows,
    chronological_split,
    grid_cell_index,
    haversine_km,
    in_porto_bounds,
    parse_polyline,
    speed_to_tci,
    time_bin_index,
)


def test_haversine_known_distance():
    # Roughly 1 degree of latitude is about 111km
    d = haversine_km(41.0, -8.6, 42.0, -8.6)
    assert 110 < d < 112


def test_haversine_zero_for_same_point():
    assert haversine_km(41.15, -8.6, 41.15, -8.6) == 0.0


def test_parse_polyline_valid():
    points = parse_polyline("[[-8.61,41.14],[-8.62,41.15]]")
    assert points == [[-8.61, 41.14], [-8.62, 41.15]]


def test_parse_polyline_empty():
    assert parse_polyline("[]") == []
    assert parse_polyline("") == []


def test_grid_cell_index_consistent_for_nearby_points(monkeypatch):
    import src.config as config
    monkeypatch.setattr(config, "GRID_CELL_SIZE_DEG", 0.02)
    monkeypatch.setattr(config, "PORTO_MIN_LAT", 41.0)
    monkeypatch.setattr(config, "PORTO_MIN_LON", -8.8)

    cell_a = grid_cell_index(41.101, -8.601)
    cell_b = grid_cell_index(41.109, -8.609)
    assert cell_a == cell_b  # both within the same 0.02-degree cell


def test_time_bin_index_groups_correctly(monkeypatch):
    import src.config as config
    monkeypatch.setattr(config, "TIME_BIN_MINUTES", 15)

    t0 = 1_600_000_000  # arbitrary epoch second, aligned for the test
    t0 = (t0 // (15 * 60)) * (15 * 60)  # snap to a bin boundary
    assert time_bin_index(t0) == time_bin_index(t0 + 60)
    assert time_bin_index(t0) != time_bin_index(t0 + 15 * 60)


def test_in_porto_bounds():
    assert in_porto_bounds(41.15, -8.6) is True
    assert in_porto_bounds(50.0, -8.6) is False


def test_speed_to_tci_zero_at_free_flow(monkeypatch):
    import src.config as config
    monkeypatch.setattr(config, "FREE_FLOW_PERCENTILE", 1.0)

    speeds = pd.DataFrame({"cell1": [50.0, 50.0, 50.0]})
    tci = speed_to_tci(speeds)
    assert np.allclose(tci["cell1"].to_numpy(), 0.0, atol=1e-6)


def test_speed_to_tci_positive_when_congested(monkeypatch):
    import src.config as config
    monkeypatch.setattr(config, "FREE_FLOW_PERCENTILE", 1.0)

    speeds = pd.DataFrame({"cell1": [50.0, 25.0, 50.0]})
    tci = speed_to_tci(speeds)
    assert tci["cell1"].iloc[1] == 0.5  # half of free-flow speed -> TCI 0.5
    assert tci["cell1"].iloc[0] == 0.0


def test_build_windows_shapes():
    series = np.arange(20, dtype=np.float32)
    X, y = build_windows(series, input_steps=5, horizon=2)
    assert X.shape[1] == 5
    assert len(X) == len(y)


def test_chronological_split(monkeypatch):
    import src.config as config
    monkeypatch.setattr(config, "TRAIN_FRACTION", 0.7)
    monkeypatch.setattr(config, "VAL_FRACTION", 0.1)
    train_end, val_end = chronological_split(1000)
    assert train_end == 700
    assert val_end == 800

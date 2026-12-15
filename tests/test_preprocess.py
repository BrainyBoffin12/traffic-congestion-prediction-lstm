
import numpy as np
import pandas as pd

from src.data.preprocess import (
    haversine_km,
    parse_polyline,
    in_bounds,
    grid_cell_index,
    chronological_split,
    prepare_tci,
    generate_datasets,
)


def test_haversine_known_distance():
    distance = haversine_km(41.0, -8.6, 42.0, -8.6)
    assert 110 < distance < 112


def test_haversine_zero_distance():
    assert haversine_km(41.15, -8.6, 41.15, -8.6) == 0.0


def test_parse_polyline_valid():
    points = parse_polyline("[[-8.61,41.14],[-8.62,41.15]]")
    assert points == [[-8.61, 41.14], [-8.62, 41.15]]


def test_parse_polyline_empty_or_invalid():
    assert parse_polyline("[]") == []
    assert parse_polyline("") == []
    assert parse_polyline("invalid") == []


def test_grid_cell_index_consistent_for_nearby_points(monkeypatch):
    import src.config as config

    monkeypatch.setattr(config, "GRID_CELL_SIZE_DEG", 0.02)
    monkeypatch.setattr(config, "PORTO_MIN_LAT", 41.0)
    monkeypatch.setattr(config, "PORTO_MIN_LON", -8.8)

    cell_a = grid_cell_index(41.101, -8.601)
    cell_b = grid_cell_index(41.109, -8.609)

    assert cell_a == cell_b


def test_in_bounds():
    assert in_bounds(41.15, -8.6) is True
    assert in_bounds(50.0, -8.6) is False


def test_chronological_split(monkeypatch):
    import src.config as config

    monkeypatch.setattr(config, "TRAIN_FRACTION", 0.7)
    monkeypatch.setattr(config, "VAL_FRACTION", 0.1)

    train_end, val_end = chronological_split(1000)

    assert train_end == 700
    assert val_end == 800


def test_prepare_tci_uses_training_period_statistics(monkeypatch):
    import src.config as config

    monkeypatch.setattr(config, "MIN_TOTAL_OBSERVATIONS_PER_CELL", 1)
    monkeypatch.setattr(config, "FREE_FLOW_PERCENTILE", 0.95)

    speed = pd.DataFrame({
        "cell1": [50.0, 40.0, 25.0, 10.0]
    })

    counts = pd.DataFrame({
        "cell1": [5, 5, 5, 5]
    })

    tci, observed, cells = prepare_tci(
        speed, counts, train_end=2
    )

    # Free-flow reference must come from training values only.
    expected_free_flow = np.quantile([50.0, 40.0], 0.95)
    expected_tci = 1.0 - 25.0 / expected_free_flow

    assert cells == ["cell1"]
    assert np.isclose(tci[2, 0], expected_tci)
    assert observed[2, 0]


def test_prepare_tci_preserves_observation_mask(monkeypatch):
    import src.config as config

    monkeypatch.setattr(config, "MIN_TOTAL_OBSERVATIONS_PER_CELL", 1)

    speed = pd.DataFrame({
        "cell1": [50.0, np.nan, 25.0, np.nan]
    })

    counts = pd.DataFrame({
        "cell1": [5, 0, 5, 0]
    })

    tci, observed, cells = prepare_tci(
        speed, counts, train_end=2
    )

    assert cells == ["cell1"]
    assert observed[:, 0].tolist() == [True, False, True, False]

    # Missing values are imputed, but remain marked as unobserved.
    assert np.isfinite(tci).all()


def test_generate_datasets_have_common_targets_and_splits(tmp_path):
    import src.config as config

    monkeypatch_values = {
        "FORECAST_HORIZON_STEPS": 2
    }

    original_horizon = config.FORECAST_HORIZON_STEPS

    try:
        config.FORECAST_HORIZON_STEPS = monkeypatch_values[
            "FORECAST_HORIZON_STEPS"
        ]

        tci = np.random.default_rng(42).random(
            (100, 2)
        ).astype(np.float32)

        observed = np.ones((100, 2), dtype=bool)

        generate_datasets(
            tci,
            observed,
            train_end=60,
            val_end=80,
            output=tmp_path
        )

        datasets = {
            size: np.load(tmp_path / f"windows_{size}.npz")
            for size in (8, 16, 24)
        }

        for size, data in datasets.items():
            assert data["X"].shape[1] == size
            assert len(data["X"]) == len(data["y"])
            assert np.isfinite(data["X"]).all()
            assert np.isfinite(data["y"]).all()

        assert np.array_equal(
            datasets[8]["y"], datasets[16]["y"]
        )

        assert np.array_equal(
            datasets[16]["y"], datasets[24]["y"]
        )

        assert np.array_equal(
            datasets[8]["split"], datasets[16]["split"]
        )

        assert np.array_equal(
            datasets[16]["split"], datasets[24]["split"]
        )

        for data in datasets.values():
            data.close()

    finally:
        config.FORECAST_HORIZON_STEPS = original_horizon

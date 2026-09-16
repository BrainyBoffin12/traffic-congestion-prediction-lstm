"""
Evaluate the trained LSTM against the persistence baseline.

Usage:
    python -m src.evaluate --ckpt checkpoints/lstm_best.pt
"""

import argparse
import logging
from pathlib import Path

import torch
from sklearn.metrics import mean_absolute_error, r2_score

from src import config
from src.baseline.simple_baselines import mae, persistence_forecast
from src.data.dataset import load_split
from src.models.lstm import LSTMCongestionForecaster

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=config.DATA_PROCESSED_DIR / "windows.npz")
    args = parser.parse_args()

    test_set = load_split(args.data, "test")
    logger.info("test windows: %d", len(test_set))

    model = LSTMCongestionForecaster(
        input_size=1, hidden_size=config.HIDDEN_SIZE,
        num_layers=config.NUM_LAYERS, dropout=config.DROPOUT,
    )
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()

    with torch.no_grad():
        preds = model(test_set.X).numpy()
    y_true = test_set.y.numpy()

    lstm_mae = mean_absolute_error(y_true, preds)
    lstm_r2 = r2_score(y_true, preds)
    logger.info("LSTM — MAE=%.4f TCI  R2=%.4f", lstm_mae, lstm_r2)

    X_np = test_set.X.squeeze(-1).numpy()
    persistence_preds = persistence_forecast(X_np)
    persistence_mae = mae(y_true, persistence_preds)
    logger.info("Persistence baseline — MAE=%.4f TCI", persistence_mae)

    improvement = 100 * (persistence_mae - lstm_mae) / persistence_mae
    logger.info("LSTM improves on persistence by %.1f%%", improvement)


if __name__ == "__main__":
    main()

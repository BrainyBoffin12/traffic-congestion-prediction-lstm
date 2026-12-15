
"""
Evaluate an LSTM model against the persistence baseline.

Usage:
    python -m src.evaluate --ckpt checkpoints/lstm_8step.pt --data processed/windows_8.npz
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config
from src.data.dataset import load_split
from src.models.lstm import LSTMCongestionForecaster

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args()

    # Load the untouched test set.
    test_set = load_split(args.data, "test")
    logger.info("Test samples: %d", len(test_set))

    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False
    )

    # Reconstruct the model.
    model = LSTMCongestionForecaster(
        input_size=1,
        hidden_size=config.HIDDEN_SIZE,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT,
    )

    checkpoint = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(checkpoint)
    model.eval()

    # Predict in batches to avoid excessive memory use.
    predictions = []

    with torch.no_grad():
        for X_batch, _ in test_loader:
            batch_predictions = model(X_batch)
            predictions.append(batch_predictions.numpy())

    y_pred = np.concatenate(predictions)
    y_true = test_set.y.numpy()

    # Persistence: predict that congestion stays at its last observed value.
    X_np = test_set.X.squeeze(-1).numpy()
    persistence_pred = X_np[:, -1]

    # Calculate metrics.
    lstm_mae = mean_absolute_error(y_true, y_pred)
    lstm_rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    lstm_r2 = r2_score(y_true, y_pred)

    persistence_mae = mean_absolute_error(y_true, persistence_pred)
    persistence_rmse = np.sqrt(
        mean_squared_error(y_true, persistence_pred)
    )
    persistence_r2 = r2_score(y_true, persistence_pred)

    improvement = (
        100 * (persistence_mae - lstm_mae) / persistence_mae
    )

    logger.info("========== LSTM RESULTS ==========")
    logger.info("MAE:  %.5f", lstm_mae)
    logger.info("RMSE: %.5f", lstm_rmse)
    logger.info("R²:   %.5f", lstm_r2)

    logger.info("======= PERSISTENCE BASELINE =======")
    logger.info("MAE:  %.5f", persistence_mae)
    logger.info("RMSE: %.5f", persistence_rmse)
    logger.info("R²:   %.5f", persistence_r2)

    logger.info("====================================")
    logger.info(
        "LSTM MAE improvement over persistence: %.2f%%",
        improvement
    )


if __name__ == "__main__":
    main()

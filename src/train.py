"""
Train the LSTM Traffic Congestion Index forecaster.

Usage:
    python -m src.train --ckpt checkpoints/lstm_best.pt
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src import config
from src.data.dataset import load_split
from src.models.lstm import LSTMCongestionForecaster

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def train_loop(model, train_loader, val_loader, epochs, ckpt_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    criterion = torch.nn.L1Loss()

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds = model(X_batch)
                val_losses.append(criterion(preds, y_batch).item())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        logger.info("epoch %d/%d — train_mae=%.4f val_mae=%.4f", epoch, epochs, train_loss, val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)
            logger.info("  -> saved new best checkpoint to %s", ckpt_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
                logger.info("Early stopping at epoch %d", epoch)
                break

    return best_val_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DATA_PROCESSED_DIR / "windows.npz")
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--ckpt", type=Path, default=config.CHECKPOINT_DIR / "lstm_best.pt")
    args = parser.parse_args()

    torch.manual_seed(config.RANDOM_SEED)

    train_set = load_split(args.data, "train")
    val_set = load_split(args.data, "val")
    logger.info("train windows: %d, val windows: %d", len(train_set), len(val_set))

    train_loader = DataLoader(train_set, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=config.BATCH_SIZE, shuffle=False)

    model = LSTMCongestionForecaster(
        input_size=1, hidden_size=config.HIDDEN_SIZE,
        num_layers=config.NUM_LAYERS, dropout=config.DROPOUT,
    )
    train_loop(model, train_loader, val_loader, args.epochs, args.ckpt)


if __name__ == "__main__":
    main()

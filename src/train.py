import argparse
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src import config
from src.data.dataset import load_split
from src.models.lstm import LSTMCongestionForecaster


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)


def train_loop(model, train_loader, val_loader, epochs, ckpt_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )

    criterion = torch.nn.L1Loss()

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        start_time = time.time()

        model.train()
        train_total_loss = 0.0
        train_total_samples = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)

            loss.backward()
            optimizer.step()

            batch_size = len(y_batch)
            train_total_loss += loss.item() * batch_size
            train_total_samples += batch_size

        train_loss = train_total_loss / train_total_samples

        model.eval()
        val_total_loss = 0.0
        val_total_samples = 0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)

                batch_size = len(y_batch)
                val_total_loss += loss.item() * batch_size
                val_total_samples += batch_size

        val_loss = val_total_loss / val_total_samples

        elapsed = time.time() - start_time

        logger.info(
            "Epoch %d/%d | train_MAE=%.5f | val_MAE=%.5f | %.1fs",
            epoch, epochs, train_loss, val_loss, elapsed
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)

            logger.info("Saved best checkpoint: %s", ckpt_path)

        else:
            epochs_without_improvement += 1

            if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
                logger.info("Early stopping at epoch %d", epoch)
                break

    return best_val_loss


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", type=Path,
                        default=config.DATA_PROCESSED_DIR / "windows.npz")

    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)

    parser.add_argument("--ckpt", type=Path,
                        default=config.CHECKPOINT_DIR / "lstm_best.pt")

    parser.add_argument("--train-stride", type=int, default=1)

    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)

    args = parser.parse_args()

    random.seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.RANDOM_SEED)

    train_set = load_split(
        args.data, "train", stride=args.train_stride
    )

    val_set = load_split(
        args.data, "val"
    )

    logger.info("Device: %s", "cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training samples: %d", len(train_set))
    logger.info("Validation samples: %d", len(val_set))
    logger.info("Training stride: %d", args.train_stride)
    logger.info("Batch size: %d", args.batch_size)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False
    )

    model = LSTMCongestionForecaster(
        input_size=1,
        hidden_size=config.HIDDEN_SIZE,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT
    )

    train_loop(
        model,
        train_loader,
        val_loader,
        args.epochs,
        args.ckpt
    )


if __name__ == "__main__":
    main()
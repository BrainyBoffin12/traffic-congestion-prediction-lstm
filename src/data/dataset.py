
import numpy as np
import torch
from torch.utils.data import Dataset


class TCIWindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32)).unsqueeze(-1)
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_split(npz_path, split_name: str, stride: int = 1):
    data = np.load(npz_path)

    mask = data["split"] == split_name
    X = data["X"][mask]
    y = data["y"][mask]

    if stride > 1:
        X = X[::stride]
        y = y[::stride]

    return TCIWindowDataset(X, y)

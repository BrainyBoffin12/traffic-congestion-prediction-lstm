import numpy as np
import torch
from torch.utils.data import Dataset


class TCIWindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).unsqueeze(-1)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_split(npz_path, split_name: str) -> TCIWindowDataset:
    data = np.load(npz_path, allow_pickle=True)
    mask = data["split"] == split_name
    return TCIWindowDataset(data["X"][mask], data["y"][mask])

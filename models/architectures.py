"""
Black-box model architectures and PyTorch Dataset classes for all experiments.

Contents:
    Models:   MNISTNet, COPDNet, DivorceNet, RNNClassifier
    Datasets: COPDDataset, DivorceDataset, DrugDataset, IMDBDataset, pad_collate
"""

import io
import os

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence


# ══════════════════════════════════════════════════════════════════════════════
# Model Architectures
# ══════════════════════════════════════════════════════════════════════════════

class MNISTNet(nn.Module):
    """Two-layer CNN for MNIST (28×28 greyscale, 10 classes)."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 200, kernel_size=6, stride=2)   # → 12×12×200
        self.conv2 = nn.Conv2d(200, 200, kernel_size=6, stride=2) # →  4×4×200
        self.bn1   = nn.BatchNorm2d(200)
        self.fc1   = nn.Linear(3200, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.conv2(x))
        return self.fc1(torch.flatten(x, start_dim=1))


class COPDNet(nn.Module):
    """Fully-connected MLP for the COPDGene gene-expression dataset."""

    def __init__(self, input_dim=1077, hidden_dim=200, num_layers=3, dropout=0.0):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, hidden_dim)
        layers = []
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))
        self.hidden = nn.Sequential(*layers)
        self.fc_out = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc_in(x))
        x = self.hidden(x)
        return self.fc_out(x).reshape(-1)


class DivorceNet(nn.Module):
    """Three-layer MLP for the Divorce Predictors dataset."""

    def __init__(self, input_dim=54, hidden_dim=50):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x).reshape(-1)


class RNNClassifier(nn.Module):
    """
    Single-layer GRU for binary sentiment classification (IMDB).

    The model accepts packed sequences; pass (x, x_lengths) to forward.
    """

    def __init__(self, vocab_size=10000, hidden_dim=500, word_feat=300, use_glove=True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, word_feat)
        self.proj = nn.Linear(word_feat, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, 1)

        if use_glove:
            self._load_glove()

    def _load_glove(self):
        glove_path = "preprocessed_data/glove_embeddings.npy"
        if os.path.exists(glove_path):
            glove = np.load(glove_path)
            self.embedding.weight.data.copy_(torch.from_numpy(glove[:self.embedding.num_embeddings]))
            print("GloVe embeddings loaded.")

    def forward(self, x, x_lens):
        embed = self.proj(self.embedding(x))
        packed = pack_padded_sequence(embed, x_lens.data.tolist(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.fc_out(hidden[-1]).squeeze(1)


# ══════════════════════════════════════════════════════════════════════════════
# Dataset Classes
# ══════════════════════════════════════════════════════════════════════════════

class COPDDataset(Dataset):
    """COPDGene RNA-seq gene expression dataset (binary: smoker / non-smoker)."""

    def __init__(self, data_path, train=True):
        with h5py.File(data_path, "r") as f:
            split = "train" if train else "test"
            self.data   = torch.tensor(np.array(f[f"data_{split}"]),  dtype=torch.float32)
            self.labels = torch.tensor(np.array(f[f"label_{split}"]))
            self.gene_names = np.array(f["gene_name"])

    def __len__(self):  return self.data.shape[0]
    def __getitem__(self, i): return self.data[i], self.labels[i]


class DivorceDataset(Dataset):
    """UCI Divorce Predictors dataset (binary classification)."""

    def __init__(self, data_path, train=True):
        with h5py.File(data_path, "r") as f:
            split = "train" if train else "test"
            self.data   = torch.tensor(np.array(f[f"data_{split}"]),  dtype=torch.float32)
            self.labels = torch.tensor(np.array(f[f"label_{split}"]))

    def __len__(self):  return self.data.shape[0]
    def __getitem__(self, i): return self.data[i], self.labels[i]


class DrugDataset(Dataset):
    """UCI Drug Consumption dataset (binary: consumed LSD or not)."""

    def __init__(self, data_path, train=True):
        with h5py.File(data_path, "r") as f:
            split = "train" if train else "test"
            self.data   = np.array(f[f"data_{split}"])
            self.labels = np.array(f[f"label_{split}"])

    def __len__(self):  return self.data.shape[0]
    def __getitem__(self, i): return self.data[i], self.labels[i]


class IMDBDataset(Dataset):
    """
    Large Movie Review Dataset (binary sentiment).

    Reads pre-tokenised text files (imdb_train.txt / imdb_test.txt).
    Each line is a space-separated list of integer token IDs.
    """

    def __init__(self, data_path, vocab_size=10000, max_length=400, train=True,
                 labels_only=True, padding=False):
        self.max_length = max_length
        self.padding = padding
        filename = "imdb_train.txt" if train else "imdb_test.txt"

        x = []
        with io.open(os.path.join(data_path, filename), "r", encoding="utf-8") as f:
            for line in f:
                ids = np.asarray(line.strip().split(), dtype=int)
                ids[ids >= vocab_size] = 1   # map OOV to <UNK>
                x.append(ids[:max_length])


        y = np.zeros(25000)
        y[:12500] = 1

        self.data  = x
        self.label = y

    def __len__(self): return len(self.data)

    def __getitem__(self, i):
        x = torch.tensor(self.data[i])
        y = torch.tensor(self.label[i])
        if self.padding:
            pad_len = self.max_length - len(x)
            if pad_len > 0:
                x = torch.cat([x, torch.zeros(pad_len, dtype=torch.int)])
        return x, y


def pad_collate(batch):
    """
    Collate variable-length sequences by padding to the longest sequence,
    then sorting by descending length (required for PackedSequence).
    """
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    xs_padded = pad_sequence(xs, batch_first=True, padding_value=0)
    ys = torch.stack(list(ys))

    sorted_lengths, sorted_idx = lengths.sort(descending=True)
    return xs_padded[sorted_idx], ys[sorted_idx], sorted_lengths

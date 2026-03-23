"""
Training scripts for all black-box models used in the experiments.

Run any trainer from the command line:
    python models/train.py --model mnist   --data_dir ./data
    python models/train.py --model cifar10 --data_dir ./data
    python models/train.py --model copd    --data_path ./data/COPD.h5
    python models/train.py --model divorce --data_path ./data/divorce.h5
    python models/train.py --model imdb    --data_path ./data/IMDB/preprocessed_data
    python models/train.py --model census  --data_dir ./data
    python models/train.py --model drug    --data_path ./data/drug_consumption.data
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from models.architectures import (
    MNISTNet, COPDNet, DivorceNet, RNNClassifier,
    COPDDataset, DivorceDataset, IMDBDataset, pad_collate,
)


# ─── Shared helpers ────────────────────────────────────────────────────────────

def accuracy(model, loader, device, binary=False):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device), batch[1].to(device)
            out = model(x) if not isinstance(model, RNNClassifier) else model(x, batch[2].to(device))
            if binary:
                pred = (out >= 0.0)
                truth = (y >= 0.5)
            else:
                pred = out.argmax(dim=1)
                truth = y
            correct += pred.eq(truth).sum().item()
            total += y.shape[0]
    return correct / total


def save_checkpoint(model, optimizer, scheduler, epoch, path):
    torch.save({
        "epoch": epoch, "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
    }, path)


# ─── MNIST ─────────────────────────────────────────────────────────────────────

def train_mnist(data_dir="./data", save_path="./files/trained_bb_models/mnist_model.pt",
                epochs=20, lr=0.01, batch_size=32):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tf = transforms.ToTensor()
    train_loader = DataLoader(datasets.MNIST(data_dir, train=True,  download=True, transform=tf),
                              batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(datasets.MNIST(data_dir, train=False, download=True, transform=tf),
                              batch_size=batch_size, shuffle=False)

    model = MNISTNet().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.1)

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            nn.CrossEntropyLoss()(model(x), y).backward()
            optimizer.step()
        scheduler.step()
        print(f"Epoch {epoch:3d} | test acc {accuracy(model, test_loader, device):.4f}")

    torch.save(model, save_path)
    print(f"Saved → {save_path}")


# ─── CIFAR-10 ──────────────────────────────────────────────────────────────────

def train_cifar10(data_dir="./data", save_path="./files/trained_bb_models/cifar10_model.pt",
                  epochs=80, lr=0.001, batch_size=128):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mean, std = [0.507, 0.487, 0.441], [0.267, 0.256, 0.276]

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    train_loader = DataLoader(datasets.CIFAR10(data_dir, train=True,  download=True, transform=train_tf),
                              batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf),
                              batch_size=batch_size, shuffle=False)

    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=60, gamma=0.1)

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            nn.CrossEntropyLoss()(model(x), y).backward()
            optimizer.step()
        scheduler.step()
        print(f"Epoch {epoch:3d} | test acc {accuracy(model, test_loader, device):.4f}")

    torch.save(model, save_path)
    print(f"Saved → {save_path}")


# ─── COPD ──────────────────────────────────────────────────────────────────────

def train_copd(data_path, save_path="./files/trained_bb_models/copd_model.pt",
               epochs=800, lr=0.001, batch_size=32):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_set = COPDDataset(data_path, train=True)
    test_set  = COPDDataset(data_path, train=False)
    train_loader = DataLoader(train_set, batch_size=len(train_set), shuffle=True)
    test_loader  = DataLoader(test_set,  batch_size=len(test_set),  shuffle=False)

    model = COPDNet(input_dim=1077, hidden_dim=200, num_layers=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=300, gamma=0.1)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device).double()
            optimizer.zero_grad()
            criterion(model(x), y).backward()
            optimizer.step()
        scheduler.step()
        if epoch % 50 == 0:
            print(f"Epoch {epoch:4d} | test acc {accuracy(model, test_loader, device, binary=True):.4f}")

    torch.save(model, save_path)
    print(f"Saved → {save_path}")


# ─── Divorce ───────────────────────────────────────────────────────────────────

def train_divorce(data_path, save_path="./files/trained_bb_models/divorce_model.pt",
                  epochs=30, lr=0.1):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_set = DivorceDataset(data_path, train=True)
    test_set  = DivorceDataset(data_path, train=False)
    train_loader = DataLoader(train_set, batch_size=len(train_set), shuffle=True)
    test_loader  = DataLoader(test_set,  batch_size=len(test_set),  shuffle=False)

    model = DivorceNet(input_dim=54, hidden_dim=50).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device).double()
            optimizer.zero_grad()
            criterion(model(x), y).backward()
            optimizer.step()
        scheduler.step()
        print(f"Epoch {epoch:3d} | test acc {accuracy(model, test_loader, device, binary=True):.4f}")

    torch.save(model, save_path)
    print(f"Saved → {save_path}")


# ─── IMDB (RNN) ────────────────────────────────────────────────────────────────

def train_imdb(data_path, save_path="./files/trained_bb_models/imdb_rnn_model.pt",
               epochs=15, lr=0.0001, batch_size=128):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_set = IMDBDataset(data_path, vocab_size=10000, max_length=400, train=True)
    from torch.utils.data import random_split
    train_set, val_set = random_split(train_set, [20000, 5000])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,  collate_fn=pad_collate)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False, collate_fn=pad_collate)

    model = RNNClassifier(vocab_size=10000, hidden_dim=500, word_feat=300).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            x, y, lens = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            optimizer.zero_grad()
            criterion(model(x, lens), y).backward()
            optimizer.step()

        # Validation accuracy
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in val_loader:
                x, y, lens = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                pred = model(x, lens) >= 0.0
                correct += pred.eq(y >= 0.5).sum().item()
                total += y.shape[0]
        print(f"Epoch {epoch:3d} | val acc {correct/total:.4f}")

    torch.save(model, save_path)
    print(f"Saved → {save_path}")


# ─── Census (XGBoost) ──────────────────────────────────────────────────────────

def train_census(data_dir, save_path="./files/trained_bb_models/census_model.json"):
    import pandas as pd
    import xgboost as xgb
    from sklearn import metrics as sk

    X_train = pd.read_pickle(os.path.join(data_dir, "census_x_train.pkl"))
    y_train = np.loadtxt(os.path.join(data_dir, "census_y_train.csv"))
    X_test  = pd.read_pickle(os.path.join(data_dir, "census_x_test.pkl"))
    y_test  = np.loadtxt(os.path.join(data_dir, "census_y_test.csv"))

    params = {"eta": 0.01, "objective": "binary:logistic", "subsample": 0.5,
              "base_score": np.mean(y_train), "eval_metric": "logloss"}
    model = xgb.train(params, xgb.DMatrix(X_train, label=y_train), 5000,
                      evals=[(xgb.DMatrix(X_test, label=y_test), "test")],
                      verbose_eval=100, early_stopping_rounds=20)
    pred = (model.predict(xgb.DMatrix(X_test)) >= 0.5).astype(int)
    print(f"Test accuracy: {sk.accuracy_score(y_test, pred):.4f}")
    model.save_model(save_path)
    print(f"Saved → {save_path}")


# ─── Drug (Random Forest) ──────────────────────────────────────────────────────

def train_drug(data_path, save_path="./files/trained_bb_models/drug_model.pkl"):
    import h5py, pickle
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn import metrics as sk

    df = pd.read_csv(data_path)
    df = df[["Nicotine","Crack","Meth","Heroin","Cannabis","Mushrooms","LSD"]]
    for col in df.columns:
        df[col] = (df[col] != "CL0").astype(int)

    X = df[["Nicotine","Crack","Meth","Heroin","Cannabis","Mushrooms"]]
    y = df["LSD"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)

    model = RandomForestClassifier(max_features=None, random_state=1)
    model.fit(X_train, y_train)
    print(f"Test accuracy: {sk.accuracy_score(y_test, model.predict(X_test)):.4f}")

    # Also save h5 dataset for use during evaluation
    h5_path = os.path.join(os.path.dirname(data_path), "drug.h5")
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("data_train",  data=X_train)
        f.create_dataset("label_train", data=y_train)
        f.create_dataset("data_test",   data=X_test)
        f.create_dataset("label_test",  data=y_test)

    with open(save_path, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved → {save_path}")


# ─── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model",     required=True,
                   choices=["mnist","cifar10","copd","divorce","imdb","census","drug"])
    p.add_argument("--data_dir",  default="./data")
    p.add_argument("--data_path", default=None)
    p.add_argument("--save_dir",  default="./files/trained_bb_models")
    args = p.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    if args.model == "mnist":
        train_mnist(args.data_dir, save_path=f"{args.save_dir}/mnist_model.pt")
    elif args.model == "cifar10":
        train_cifar10(args.data_dir, save_path=f"{args.save_dir}/cifar10_model.pt")
    elif args.model == "copd":
        train_copd(args.data_path, save_path=f"{args.save_dir}/copd_model.pt")
    elif args.model == "divorce":
        train_divorce(args.data_path, save_path=f"{args.save_dir}/divorce_model.pt")
    elif args.model == "imdb":
        train_imdb(args.data_path, save_path=f"{args.save_dir}/imdb_rnn_model.pt")
    elif args.model == "census":
        train_census(args.data_dir, save_path=f"{args.save_dir}/census_model.json")
    elif args.model == "drug":
        train_drug(args.data_path, save_path=f"{args.save_dir}/drug_model.pkl")

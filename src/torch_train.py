import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.mlp import init_params
from src.torch_mlp import DigitClassifier, load_split_tensors, load_numpy_params

ROOT_DIR = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT_DIR / "runs"

def train(model, X_train, y_train, X_val, y_val, lr, batch_size, n_epochs, seed):
    rng = np.random.default_rng(seed)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    history = {"train_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(n_epochs):
        model.train()
        order = torch.from_numpy(rng.permutation(len(X_train)))
        for start in range(0, len(X_train), batch_size):
            batch_idx = order[start:start + batch_size]
            loss = loss_fn(model(X_train[batch_idx]), y_train[batch_idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            train_logits = model(X_train)
            val_logits = model(X_val)
            train_loss = loss_fn(train_logits, y_train).item()
            train_acc = (train_logits.argmax(1) == y_train).double().mean().item()
            val_acc = (val_logits.argmax(1) == y_val).double().mean().item()
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            print(f"epoch {epoch + 1:2d} | loss {train_loss:.4f} | "
                  f"train {train_acc:.4f} | val {val_acc:.4f}")

    return history

def parse_args():
    """Parse command line arguments for epochs and learning rate."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=0.3)
    args = parser.parse_args()
    return args

def main():
    commit = subprocess.run(["git", "describe", "--always", "--dirty"],
                            cwd=ROOT_DIR, capture_output=True, text=True).stdout.strip()
    started = datetime.now()
    stamp = started.strftime("%Y-%m-%d_%H%M%S")

    args = parse_args()
    n_epochs = args.epochs
    lr = args.lr
    batch_size = 128

    data_shuffle_seed = 0
    init_params_seed = 0
    epoch_shuffle_seed = 0
    seeds = {
        "data_shuffle": data_shuffle_seed,
        "init_params": init_params_seed,
        "epoch_shuffle": epoch_shuffle_seed,
    }

    X_train, X_val, y_train, y_val = load_split_tensors(seed=data_shuffle_seed)
    model = DigitClassifier(784, 128, 10).double()
    params = init_params(seed=init_params_seed)
    load_numpy_params(model, params)
    loss_fn = nn.CrossEntropyLoss()
    initial_loss = loss_fn(model(X_train), y_train)
    print(f"initial loss {initial_loss.item():.4f}")

    history = train(model, X_train, y_train, X_val, y_val, lr, batch_size, n_epochs, epoch_shuffle_seed)

    seconds = (datetime.now() - started).total_seconds()
    config = {
        "model": "mlp",
        "framework": "pytorch",
        "dtype": "float64",
        "device": "cpu",
        "epochs": n_epochs,
        "lr": lr,
        "batch_size": batch_size,
        "seeds": seeds,
        "commit": commit,
        "runtime_seconds": seconds,
    }

    folder_path = RUN_DIR / f"{stamp}_torch_mlp"
    folder_path.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), folder_path / "model.pt")
    with open(folder_path / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    with open(folder_path / "history.json", "w") as f:
        json.dump(history, f, indent=2)

if __name__ == "__main__":
    main()

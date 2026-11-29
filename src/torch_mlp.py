import torch
from torch import nn

from src.data import load_train, split_data


def load_split_tensors(seed):
    """Load and split training data, then convert into PyTorch tensors."""
    X_np, y_np = load_train()
    _, _, X_train_np, X_val_np, y_train_np, y_val_np = split_data(X_np, y_np, seed=seed)

    X_train = torch.from_numpy(X_train_np)
    X_val = torch.from_numpy(X_val_np)
    y_train = torch.from_numpy(y_train_np)
    y_val = torch.from_numpy(y_val_np)

    return X_train, X_val, y_train, y_val


class DigitClassifier(nn.Module):
    """A MLP Digit Classifier with one hidden layer: ReLU -> logits."""
    def __init__(self, n_in, n_hidden, n_out):
        super().__init__()
        self.hidden = nn.Linear(n_in, n_hidden)
        self.out = nn.Linear(n_hidden, n_out)

    def forward(self, x):
        h = torch.relu(self.hidden(x))
        return self.out(h)


def load_numpy_params(model, params):
    with torch.no_grad():
        model.hidden.weight.copy_(torch.from_numpy(params["W1"].T))
        model.hidden.bias.copy_(torch.from_numpy(params["b1"].reshape(-1)))
        model.out.weight.copy_(torch.from_numpy(params["W2"].T))
        model.out.bias.copy_(torch.from_numpy(params["b2"].reshape(-1)))

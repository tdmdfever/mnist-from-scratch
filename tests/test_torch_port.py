from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data import load_train, one_hot
from src.mlp import forward, backward, init_params
from src.torch_mlp import DigitClassifier

FINAL_MLP_DIR = Path(__file__).resolve().parent.parent / "results" / "final_mlp"


def load_numpy_params(model, params):
    with torch.no_grad():
        model.hidden.weight.copy_(torch.from_numpy(params["W1"].T))
        model.hidden.bias.copy_(torch.from_numpy(params["b1"].reshape(-1)))
        model.out.weight.copy_(torch.from_numpy(params["W2"].T))
        model.out.bias.copy_(torch.from_numpy(params["b2"].reshape(-1)))


def test_outputs_match():
    X, _ = load_train()
    X_small_batch = X[:100]

    with np.load(FINAL_MLP_DIR / "params.npz") as f:
        params = {key: f[key] for key in f}

    model = DigitClassifier(784, 128, 10).double()
    load_numpy_params(model, params)

    P, _ = forward(X_small_batch, params)
    P_np = torch.from_numpy(P)
    P_torch = torch.softmax(model(torch.from_numpy(X_small_batch)), dim=1)

    torch.testing.assert_close(P_np, P_torch)


def test_gradients_match():
    X, y = load_train()
    X_small_batch, y_small_batch = X[:100], y[:100]
    labels = torch.tensor(y_small_batch)
    Y_small_batch = one_hot(y_small_batch)
    params = init_params()

    model = DigitClassifier(784, 128, 10).double()
    load_numpy_params(model, params)

    _, cache = forward(X_small_batch, params)
    grads = backward(params, cache, Y_small_batch)
    cel = nn.CrossEntropyLoss()
    loss = cel(model(torch.from_numpy(X_small_batch)), labels)
    loss.backward()

    torch.testing.assert_close(model.hidden.weight.grad, torch.from_numpy(grads["W1"].T))
    torch.testing.assert_close(model.hidden.bias.grad, torch.from_numpy(grads["b1"].reshape(-1)))
    torch.testing.assert_close(model.out.weight.grad, torch.from_numpy(grads["W2"].T))
    torch.testing.assert_close(model.out.bias.grad, torch.from_numpy(grads["b2"].reshape(-1)))

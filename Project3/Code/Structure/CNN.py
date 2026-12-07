"""
LLM declaration (Claude Code, 2026-12-05): this whole file was written by Claude Code at the
user's request, after an agreed plan (own CV loop with StratifiedKFold instead of skorch/GridSearchCV).

Contents
- to_images      : (n, 784) or (n, 28, 28) array in [0, 1]  ->  torch float32 tensor (n, 1, 28, 28)
- SmallCNN       : [Conv 3x3 -> ReLU -> MaxPool 2x2] x len(n_filters) -> Flatten -> Linear -> ReLU
                   -> Dropout -> Linear (logits). No softmax: nn.CrossEntropyLoss applies log-softmax.
- n_params       : number of trainable parameters
- predict_proba  : class probabilities in eval mode (dropout off), batched, no gradients
- CNNPredictor   : sklearn-style wrapper (classes_, predict_proba, predict) for Evaluation.evaluate
                   (added 2026-12-07, LLM declaration (Claude Code))
- train_cnn      : Adam + shuffled minibatches; returns per-epoch history (train/val accuracy and
                   loss, cumulative training time)
- cv_search_cnn  : own CV loop over a list of hyperparameter candidates and the given folds.
                   Every fold is trained once to `epochs`, and the validation score is recorded after
                   every epoch, so "epochs" is searched for free (CV-based early stopping).
                   Returns a long DataFrame, one row per (configuration, epoch), with the same columns
                   as Gridsearch.search_table (val, val_se, train, fit_time), so the heat map and
                   one-SE code from the FFNN part can be reused.
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ARCH_KEYS = ("n_filters", "n_hidden", "dropout")   # passed to SmallCNN
TRAIN_KEYS = ("lr", "weight_decay")                # passed to train_cnn


def to_images(X):
    """Reshape flattened (or 28x28) images in [0, 1] to a float32 tensor of shape (n, 1, 28, 28)."""
    X = np.asarray(X, dtype=np.float32)
    return torch.from_numpy(X.reshape(len(X), 1, 28, 28))


class SmallCNN(nn.Module):
    """
    n_filters : number of filters per conv layer; its length is the number of conv layers,
                e.g. (16,) = one conv layer, (16, 32) = two conv layers.
    n_hidden  : width of the fully connected hidden layer.
    dropout   : dropout probability before the output layer.
    Padding = kernel_size // 2 ("same"), so only the 2x2 max-pooling halves the image:
    28 -> 14 -> 7 -> 3.
    """

    def __init__(self, n_filters=(16, 32), n_hidden=128, dropout=0.3, kernel_size=3,
                 n_classes=10, img_size=28):
        super().__init__()
        layers, c_in, size = [], 1, img_size
        for c_out in n_filters:
            layers += [nn.Conv2d(c_in, c_out, kernel_size, padding=kernel_size // 2),
                       nn.ReLU(),
                       nn.MaxPool2d(2)]
            c_in, size = c_out, size // 2
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c_in * size * size, n_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(n_hidden, n_classes),   # logits
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def n_params(model):
    """Number of trainable weights and biases."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_proba(model, X, batch_size=1000):
    """Softmax probabilities, shape (n, n_classes). X: tensor (n, 1, 28, 28) or numpy array."""
    if not torch.is_tensor(X):
        X = to_images(X)
    model.eval()                                   # dropout off
    out = [torch.softmax(model(X[i:i + batch_size]), dim=1) for i in range(0, len(X), batch_size)]
    return torch.cat(out).numpy()


class CNNPredictor:
    """
    LLM declaration (Claude Code, 2026-12-07): minimal sklearn-style wrapper around a trained SmallCNN,
    with classes_, predict_proba and predict, so Structure.Evaluation.evaluate can be used unchanged.
    """

    def __init__(self, model):
        self.model = model
        self.classes_ = np.arange(model.classifier[-1].out_features)

    def predict_proba(self, X):
        return predict_proba(self.model, X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def _acc_loss(proba, y):
    """Accuracy and mean cross-entropy from probabilities (y: integer labels)."""
    y = np.asarray(y)
    p_true = np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0)
    return float(np.mean(proba.argmax(1) == y)), float(-np.mean(np.log(p_true)))


def train_cnn(model, X, y, lr=1e-3, weight_decay=0.0, epochs=20, batch_size=64, seed=2026,
              X_val=None, y_val=None, eval_train=False):
    """
    Train `model` with Adam on shuffled minibatches.

    weight_decay is Adam's L2 penalty (lambda * w added to the gradient).
    The model's initial weights are NOT set here: call torch.manual_seed(seed) before building it.
    Here the seed controls the minibatch shuffling.

    Train accuracy/loss per epoch:
      eval_train=False -> running average over the minibatches of the epoch (cheap, but measured
                          with dropout on and with weights that change during the epoch)
      eval_train=True  -> full evaluation of the training set after the epoch (exact, ~30 % slower)

    Returns model, history (dict of lists with one value per epoch). history["time"] is the
    cumulative training time in seconds, without the evaluation.
    """
    X = X if torch.is_tensor(X) else to_images(X)
    y_t = torch.as_tensor(np.asarray(y), dtype=torch.long)
    if X_val is not None and not torch.is_tensor(X_val):
        X_val = to_images(X_val)

    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    hist = {k: [] for k in ("epoch", "train_acc", "train_loss", "val_acc", "val_loss", "time")}
    t_train = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        perm = torch.randperm(len(X), generator=gen)
        loss_sum, correct = 0.0, 0
        for i in range(0, len(X), batch_size):
            idx = perm[i:i + batch_size]
            logits = model(X[idx])
            loss = loss_fn(logits, y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == y_t[idx]).sum().item()
        t_train += time.perf_counter() - t0

        if eval_train:
            tr_acc, tr_loss = _acc_loss(predict_proba(model, X), y)
        else:
            tr_acc, tr_loss = correct / len(X), loss_sum / len(X)
        va_acc, va_loss = (_acc_loss(predict_proba(model, X_val), y_val)
                           if X_val is not None else (np.nan, np.nan))
        for k, v in zip(hist, (epoch, tr_acc, tr_loss, va_acc, va_loss, t_train)):
            hist[k].append(v)
    return model, hist


def cv_search_cnn(candidates, X, y, cv, epochs=20, batch_size=64, seed=2026,
                  eval_train=False, verbose=True):
    """
    Own CV search for the CNN.

    candidates : iterable of dicts, e.g. sklearn's ParameterGrid(grid) or ParameterSampler(...).
                 Keys in ARCH_KEYS go to SmallCNN, keys in TRAIN_KEYS go to train_cnn.
    cv         : a splitter with .split(X, y), e.g. StratifiedKFold(5, shuffle=True, random_state=2026).
                 The folds are made once, so every configuration sees exactly the same folds.

    Every configuration and fold starts from torch.manual_seed(seed), so the configurations are
    compared with the same initialisation seed and shuffling seed.

    Returns a DataFrame with one row per (configuration, epoch):
      parameters..., epochs, val, val_se, train, val_loss, fit_time, n_params
    val_se = std/sqrt(k-1) of the fold scores (std with ddof=0, as in sklearn's std_test_score).
    fit_time is the mean cumulative training time up to that epoch.
    """
    X_img = X if torch.is_tensor(X) else to_images(X)
    y = np.asarray(y)
    folds = list(cv.split(np.zeros(len(y)), y))
    k = len(folds)
    rows = []
    t_start = time.perf_counter()
    candidates = list(candidates)

    for c, params in enumerate(candidates, 1):
        arch = {key: params[key] for key in ARCH_KEYS if key in params}
        train = {key: params[key] for key in TRAIN_KEYS if key in params}
        fold_hist = []
        for tr_idx, va_idx in folds:
            torch.manual_seed(seed)
            model = SmallCNN(**arch)
            _, hist = train_cnn(model, X_img[tr_idx], y[tr_idx], epochs=epochs,
                                batch_size=batch_size, seed=seed, X_val=X_img[va_idx],
                                y_val=y[va_idx], eval_train=eval_train, **train)
            fold_hist.append(hist)

        val = np.array([h["val_acc"] for h in fold_hist])      # shape (k, epochs)
        for e in range(epochs):
            rows.append({**params,
                         "epochs": e + 1,
                         "val": val[:, e].mean(),
                         "val_se": val[:, e].std() / np.sqrt(k - 1),
                         "train": np.mean([h["train_acc"][e] for h in fold_hist]),
                         "val_loss": np.mean([h["val_loss"][e] for h in fold_hist]),
                         "fit_time": np.mean([h["time"][e] for h in fold_hist]),
                         "n_params": n_params(model)})
        if verbose:
            best = val.mean(0).argmax()
            print(f"[{c}/{len(candidates)}] {params}  best val {val.mean(0)[best]:.4f} "
                  f"at epoch {best + 1}  ({time.perf_counter() - t_start:.0f} s total)")
    return pd.DataFrame(rows)

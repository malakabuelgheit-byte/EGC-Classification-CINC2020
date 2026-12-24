"""Feedback MLP (Elman network) classifier, written in PyTorch (Phase 2, Track A).

The hidden layer reads one ECG lead per step and also receives its own previous output:

    h[t] = tanh(W_in lead[t] + W_back h[t-1] + b)

The features that belong to no lead join before the output layer. Training is backpropagation through the steps,
with early stopping on a stratified part of the TRAINING data; the best epoch's weights are restored.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.validation import check_is_fitted, validate_data
from torch import nn

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_FEATURES = ["r_amp", "s_amp", "t_amp", "p_amp", "std", "skew", "kurt", "energy"]


class _ElmanNet(nn.Module):
    def __init__(self, n_step_features, n_other, n_hidden, n_classes, dropout):
        super().__init__()
        self.n_hidden = n_hidden
        self.inp = nn.Linear(n_step_features, n_hidden)
        self.back = nn.Linear(n_hidden, n_hidden, bias=False)  # the feedback weights
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(n_hidden + n_other, n_classes)

    def forward(self, steps, other):
        h = steps.new_zeros(len(steps), self.n_hidden)
        for t in range(steps.shape[1]):
            h = torch.tanh(self.inp(steps[:, t]) + self.back(h))
        return self.out(self.drop(torch.cat([h, other], dim=1)))


class ElmanClassifier(ClassifierMixin, BaseEstimator):
    """Parameters
    lead_columns  : 2D list of column positions, one row per lead in reading order
                    (12 x 8 for our data). Every other column is an "other" feature.
    n_hidden      : hidden units
    lr            : Adam learning rate
    weight_decay  : L2 penalty
    dropout       : dropout before the output layer
    batch_size    : mini-batch size
    max_epochs    : upper limit on epochs
    patience      : stop after this many epochs without a better validation loss
    val_fraction  : part of the TRAINING data held out for early stopping
    class_weight  : "balanced" (as in Phase 1) or None
    random_state  : seed
    """

    def __init__(self, lead_columns, n_hidden=64, lr=1e-3, weight_decay=1e-4,
                 dropout=0.2, batch_size=64, max_epochs=200, patience=15,
                 val_fraction=0.1, class_weight="balanced", random_state=42):
        self.lead_columns = lead_columns
        self.n_hidden = n_hidden
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.class_weight = class_weight
        self.random_state = random_state

    def _tensors(self, X):
        X = torch.as_tensor(X, dtype=torch.float32)
        return X[:, self.lead_idx_], X[:, self.other_idx_]

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float32)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.lead_idx_ = np.asarray(self.lead_columns, dtype=int)
        self.other_idx_ = np.setdiff1d(np.arange(X.shape[1]), self.lead_idx_)

        tr, va = train_test_split(np.arange(len(X)), test_size=self.val_fraction,
                                  stratify=y_idx, random_state=self.random_state)
        steps, other = self._tensors(X)
        target = torch.as_tensor(y_idx, dtype=torch.long)
        weight = None
        if self.class_weight is not None:
            weight = torch.as_tensor(compute_class_weight(
                self.class_weight, classes=self.classes_, y=y), dtype=torch.float32)
        loss_fn = nn.CrossEntropyLoss(weight=weight)

        # fork_rng keeps our seed from changing PyTorch's global random state
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.random_state)
            net = _ElmanNet(self.lead_idx_.shape[1], len(self.other_idx_),
                            self.n_hidden, len(self.classes_), self.dropout)
            opt = torch.optim.Adam(net.parameters(), lr=self.lr,
                                   weight_decay=self.weight_decay)
            best_loss, best_state, waited = np.inf, None, 0
            self.history_ = {"train_loss": [], "val_loss": []}
            for _ in range(self.max_epochs):
                net.train()
                total = 0.0
                for b in torch.as_tensor(tr)[torch.randperm(len(tr))].split(self.batch_size):
                    opt.zero_grad()
                    loss = loss_fn(net(steps[b], other[b]), target[b])
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    total += loss.item() * len(b)
                net.eval()
                with torch.no_grad():
                    val = loss_fn(net(steps[va], other[va]), target[va]).item()
                self.history_["train_loss"].append(total / len(tr))
                self.history_["val_loss"].append(val)
                if val < best_loss:
                    best_loss, waited = val, 0
                    self.best_epoch_ = len(self.history_["val_loss"])
                    best_state = copy.deepcopy(net.state_dict())
                else:
                    waited += 1
                    if waited >= self.patience:
                        break
        if best_state is None:
            raise RuntimeError("Training diverged: validation loss was never finite.")
        net.load_state_dict(best_state)
        self.net_ = net.eval()
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float32, reset=False)
        with torch.no_grad():
            return torch.softmax(self.net_(*self._tensors(X)).double(), dim=1).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def lead_columns(feature_names) -> list[list[int]]:
    """Positions of the 8 features of each lead: 12 rows (leads, in LEADS order) x 8 columns."""
    pos = {f: i for i, f in enumerate(feature_names)}
    return [[pos[f"{lead}_{f}"] for f in LEAD_FEATURES] for lead in LEADS]

"""Phase 2, Track B: ANFIS (Adaptive Neuro-Fuzzy Inference System, Jang 1993) as an sklearn-style classifier.

Architecture (first-order Takagi-Sugeno, 5 layers):
    L1  fuzzify      mu_ij(x_i) = exp(-(x_i - c_ij)^2 / (2 s_ij^2))      n_mfs Gaussian MFs per input ("low", "high")
    L2  rule AND     w_r = prod_i mu_{i, j_r(i)}(x_i)                      one rule per MF combination: n_mfs^n_inputs
    L3  normalise    wbar_r = w_r / sum_q w_q
    L4  consequent   f_r(x) = A_r x + b_r                                  a linear model per rule (one row per class)
    L5  output       logits = sum_r wbar_r f_r(x);   P(class) = softmax(logits)
All parameters (MF centres c, widths s, consequents A, b) are learned by gradient descent (Adam) on
class-weighted cross-entropy. Early stopping on a stratified validation split carved from the TRAINING data
only; the best epoch's weights are restored.

The rule count grows exponentially with the inputs (2^5 = 32 rules, but 2^59 for the 59 selected features),
which is why ANFIS runs on the 5 LDA components. Use it inside a Pipeline, e.g. `make_anfis_pipeline()`.
"""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
MF_NAMES = {2: ["low", "high"], 3: ["low", "medium", "high"]}


def _torch():
    import torch
    return torch


class ANFISClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_mfs=2, lr=0.01, max_epochs=400, batch_size=256, patience=25, val_frac=0.15,
                 weight_decay=1e-4, class_weight="balanced", random_state=SEED, verbose=False):
        self.n_mfs, self.lr, self.max_epochs, self.batch_size = n_mfs, lr, max_epochs, batch_size
        self.patience, self.val_frac, self.weight_decay = patience, val_frac, weight_decay
        self.class_weight, self.random_state, self.verbose = class_weight, random_state, verbose

    # -------------------------------------------------- model pieces
    def _build(self, Xs):
        torch = _torch()
        d, m, k = Xs.shape[1], self.n_mfs, len(self.classes_)
        q = np.linspace(0, 1, m + 2)[1:-1]                                  # m=2 -> 1/3, 2/3 quantiles
        c0 = np.quantile(Xs, q, axis=0).T                                    # (d, m) centres
        s0 = np.full((d, m), Xs.std(0).mean() / m)                           # (d, m) widths
        self.rule_index_ = np.array(list(itertools.product(range(m), repeat=d)))   # (R, d): MF used per input
        R = len(self.rule_index_)
        g = torch.Generator().manual_seed(self.random_state)
        self.params_ = {
            "c": torch.tensor(c0, dtype=torch.float32, requires_grad=True),
            "log_s": torch.tensor(np.log(s0), dtype=torch.float32, requires_grad=True),
            "A": (0.01 * torch.randn(R, k, d, generator=g)).requires_grad_(),
            "b": torch.zeros(R, k, requires_grad=True),
        }

    def _forward(self, xb, return_strength=False):
        torch = _torch()
        P = self.params_
        s = P["log_s"].exp()
        # L1: log-memberships (B, d, m); working in logs keeps products of 5 small numbers stable
        log_mu = -0.5 * ((xb[:, :, None] - P["c"][None]) / s[None]) ** 2
        idx = torch.as_tensor(self.rule_index_)                              # (R, d)
        d = xb.shape[1]
        # L2: log w_r = sum_i log mu_{i, j_r(i)}
        log_w = log_mu[:, torch.arange(d)[None, :], idx].sum(-1)            # (B, R)
        # L3: normalised firing strengths
        wbar = torch.softmax(log_w, dim=1)
        # L4 + L5: rule-wise linear consequents, weighted sum
        f = torch.einsum("rkd,bd->brk", P["A"], xb) + P["b"][None]          # (B, R, k)
        logits = (wbar[:, :, None] * f).sum(1)
        return (logits, wbar) if return_strength else logits

    # -------------------------------------------------- sklearn API
    def fit(self, X, y):
        torch = _torch()
        torch.manual_seed(self.random_state)
        X = np.asarray(X, np.float32); y = np.asarray(y)
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y)
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-8                    # standardise inputs (train only)
        Xs = (X - self.mean_) / self.std_
        tr, va = train_test_split(np.arange(len(Xs)), test_size=self.val_frac, stratify=yi,
                                  random_state=self.random_state)
        self._build(Xs[tr])
        cw = (compute_class_weight("balanced", classes=np.arange(len(self.classes_)), y=yi[tr])
              if self.class_weight == "balanced" else np.ones(len(self.classes_)))
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))
        opt = torch.optim.Adam(self.params_.values(), lr=self.lr, weight_decay=self.weight_decay)
        Xt, yt = torch.tensor(Xs[tr]), torch.tensor(yi[tr])
        Xv, yv = torch.tensor(Xs[va]), torch.tensor(yi[va])
        rng = np.random.default_rng(self.random_state)
        best, best_state, wait, self.history_ = np.inf, None, 0, []
        for ep in range(self.max_epochs):
            perm = rng.permutation(len(Xt))
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self._forward(Xt[b]), yt[b])
                loss.backward(); opt.step()
            with torch.no_grad():
                tl = loss_fn(self._forward(Xt), yt).item(); vl = loss_fn(self._forward(Xv), yv).item()
            self.history_.append((ep, tl, vl))
            if vl < best - 1e-4:
                best, wait = vl, 0
                best_state = {k: v.detach().clone() for k, v in self.params_.items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        for k_, v in best_state.items():
            self.params_[k_].data.copy_(v)
        self.best_epoch_ = int(np.argmin([h[2] for h in self.history_]))
        self.n_epochs_ = len(self.history_)
        if self.verbose:
            print(f"ANFIS: {len(self.rule_index_)} rules, stopped at epoch {self.n_epochs_}, best {self.best_epoch_}")
        return self

    def predict_proba(self, X):
        torch = _torch()
        Xs = (np.asarray(X, np.float32) - self.mean_) / self.std_
        with torch.no_grad():
            return torch.softmax(self._forward(torch.tensor(Xs)), 1).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

    # -------------------------------------------------- interpretation
    def n_params(self) -> int:
        return int(sum(v.numel() for v in self.params_.values()))

    def membership_functions(self, input_names=None) -> list[dict]:
        """MF centres and widths, back in the original (unstandardised) input units."""
        c = self.params_["c"].detach().numpy(); s = self.params_["log_s"].exp().detach().numpy()
        names = input_names or [f"x{i + 1}" for i in range(c.shape[0])]
        out = []
        for i, n in enumerate(names):
            for j in range(self.n_mfs):
                out.append({"input": n, "mf": MF_NAMES.get(self.n_mfs, [str(t) for t in range(self.n_mfs)])[j],
                            "centre": float(c[i, j] * self.std_[i] + self.mean_[i]),
                            "width": float(s[i, j] * self.std_[i])})
        return out

    def rule_table(self, X, input_names=None) -> list[dict]:
        """One entry per rule: its IF part in words, how much of the data it covers (mean normalised firing
        strength), and its THEN part evaluated at the rule's own centre (the class it votes for and how strongly)."""
        torch = _torch()
        Xs = (np.asarray(X, np.float32) - self.mean_) / self.std_
        names = input_names or [f"x{i + 1}" for i in range(Xs.shape[1])]
        mfn = MF_NAMES.get(self.n_mfs, [str(t) for t in range(self.n_mfs)])
        with torch.no_grad():
            _, wbar = self._forward(torch.tensor(Xs), return_strength=True)
            cover = wbar.mean(0).numpy()
            dom = np.bincount(wbar.argmax(1).numpy(), minlength=len(self.rule_index_))
            c = self.params_["c"].numpy()
            centre = c[np.arange(c.shape[0])[None, :], self.rule_index_]       # (R, d) the rule's prototype point
            f = torch.einsum("rkd,rd->rk", self.params_["A"], torch.tensor(centre, dtype=torch.float32)) + self.params_["b"]
            p = torch.softmax(f, 1).numpy()
        rows = []
        for r, ix in enumerate(self.rule_index_):
            rows.append({"rule": r, "if": " AND ".join(f"{names[i]} is {mfn[j]}" for i, j in enumerate(ix)),
                         "coverage": float(cover[r]), "records_dominated": int(dom[r]),
                         "then_class": str(self.classes_[p[r].argmax()]), "then_prob": float(p[r].max())})
        return sorted(rows, key=lambda d: -d["coverage"])


def make_anfis_pipeline(n_mfs: int = 2, n_lda: int = 5, **kw):
    """impute -> standardise -> clip +-5 sd -> LDA(n_lda) -> ANFIS. Every step is fit on training data only."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from .reduction import ClipZ
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("clip", ClipZ(5)),
                     ("lda", LinearDiscriminantAnalysis(n_components=n_lda)),
                     ("clf", ANFISClassifier(n_mfs=n_mfs, **kw))])

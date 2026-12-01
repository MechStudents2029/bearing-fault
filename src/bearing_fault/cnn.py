"""Small 1-D CNN on raw vibration windows (Day 3). Needs the optional ``[cnn]`` extra (PyTorch).

Architecture (input: one 4096-sample window, standardised per window):

    conv(1->16,  k=64, stride=8) + BN + ReLU + maxpool 2    wide first kernel (~5 ms) sees
    conv(16->32, k=3)            + BN + ReLU + maxpool 2    whole impact transients, as in
    conv(32->64, k=3)            + BN + ReLU + maxpool 2    WDCNN (Zhang et al., 2017)
    conv(64->64, k=3)            + BN + ReLU + maxpool 2
    global average pool -> dropout 0.3 -> linear(64->4)

Training: class-weighted cross-entropy (weights n / (k * n_class), like
``class_weight="balanced"`` in the Day 2 models), AdamW, a FIXED number of epochs (there is
no validation split to early-stop on without peeking at the held-out fold), random circular
shift as the only augmentation. Everything is seeded and runs deterministically on CPU.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

try:
    import torch
    from torch import nn
except ImportError as e:  # pragma: no cover - exercised only without the extra
    raise ImportError("bearing_fault.cnn needs PyTorch: pip install -e '.[cnn]'") from e

from .dataset import LABELS


@dataclass
class CNNConfig:
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    width: int = 16  # channels of the first conv; later blocks use 2x, 4x, 4x
    first_kernel: int = 64
    first_stride: int = 8
    dropout: float = 0.3
    shift_augment: bool = True
    threads: int = 4
    # "window": zero mean / unit variance per window (default, drops absolute level);
    # "global": subtract each window's mean, divide by ONE scale = the training set's RMS,
    # so relative vibration level between windows is kept (ablation).
    normalise: str = "window"

    def to_dict(self) -> dict:
        return asdict(self)


def standardise(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Zero-mean, unit-variance per window. Removes absolute vibration level on purpose:
    Day 2 showed amplitude is largely a property of the individual seeded bearing."""
    X = np.asarray(X, dtype=np.float32)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / (sd + eps)


def _block(c_in: int, c_out: int, k: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False),
        nn.BatchNorm1d(c_out),
        nn.ReLU(),
        nn.MaxPool1d(2),
    )


class BearingCNN(nn.Module):
    def __init__(self, n_classes: int = len(LABELS), cfg: CNNConfig | None = None):
        super().__init__()
        cfg = cfg or CNNConfig()
        w = cfg.width
        self.features = nn.Sequential(
            _block(1, w, cfg.first_kernel, cfg.first_stride),
            _block(w, 2 * w, 3),
            _block(2 * w, 4 * w, 3),
            _block(4 * w, 4 * w, 3),
        )
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(4 * w, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, length)
        h = self.features(x.unsqueeze(1))
        return self.head(h.mean(dim=2))


def n_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def global_scale(X: np.ndarray) -> float:
    """RMS of the mean-removed training windows (one number for the whole training set)."""
    X = np.asarray(X, dtype=np.float32)
    return float(np.sqrt(np.mean((X - X.mean(axis=1, keepdims=True)) ** 2)))


def normalise(X: np.ndarray, mode: str, scale: float | None = None) -> np.ndarray:
    if mode == "window":
        return standardise(X)
    if mode == "global":
        X = np.asarray(X, dtype=np.float32)
        return (X - X.mean(axis=1, keepdims=True)) / np.float32(scale)
    raise ValueError(f"unknown normalise mode {mode!r}")


@dataclass
class FitResult:
    model: BearingCNN
    classes: tuple[str, ...]
    loss_curve: list[float]  # mean training loss per epoch
    train_acc_curve: list[float]  # training accuracy per epoch (on augmented batches, train mode)
    normalise: str = "window"
    scale: float | None = None  # training-set scale for normalise="global"


def fit_cnn(X: np.ndarray, y: np.ndarray, cfg: CNNConfig | None = None, seed: int = 0,
            classes: tuple[str, ...] = LABELS) -> FitResult:
    """Train a BearingCNN on raw windows ``X`` (n, length) with string labels ``y``."""
    cfg = cfg or CNNConfig()
    torch.set_num_threads(cfg.threads)
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    scale = global_scale(X) if cfg.normalise == "global" else None
    Xt = torch.from_numpy(normalise(X, cfg.normalise, scale))
    yi = np.array([classes.index(v) for v in y], dtype=np.int64)
    yt = torch.from_numpy(yi)
    counts = np.bincount(yi, minlength=len(classes)).astype(np.float32)
    present = counts > 0
    w = np.zeros_like(counts)
    w[present] = counts.sum() / (present.sum() * counts[present])
    model = BearingCNN(len(classes), cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(w))
    n, length = Xt.shape
    losses, accs = [], []
    for _ in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot, correct = 0.0, 0
        for i in range(0, n, cfg.batch_size):
            b = perm[i : i + cfg.batch_size]
            xb, yb = Xt[b], yt[b]
            if cfg.shift_augment:
                s = int(torch.randint(0, length, (1,), generator=gen))
                xb = torch.roll(xb, shifts=s, dims=1)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot += loss.item() * b.numel()
            correct += int((out.argmax(1) == yb).sum())
        losses.append(tot / n)
        accs.append(correct / n)
    return FitResult(model=model, classes=tuple(classes), loss_curve=losses, train_acc_curve=accs,
                     normalise=cfg.normalise, scale=scale)


@torch.no_grad()
def predict(fit: FitResult, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    fit.model.eval()
    Xt = torch.from_numpy(normalise(X, fit.normalise, fit.scale))
    out = [fit.model(Xt[i : i + batch_size]).argmax(1).numpy() for i in range(0, len(Xt), batch_size)]
    idx = np.concatenate(out) if out else np.empty(0, dtype=int)
    return np.asarray(fit.classes)[idx]

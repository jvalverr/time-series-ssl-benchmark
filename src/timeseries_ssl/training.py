"""Shared supervised, linear-probe, and contrastive training infrastructure."""
from copy import deepcopy
import random

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .ssl import temporal_augment, ntxent_loss


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)


def device_from_name(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA explicitly requested but unavailable")
    return device


def make_loader(x: np.ndarray, y: np.ndarray | None, *, batch_size: int,
                shuffle: bool, seed: int, drop_last: bool = False) -> DataLoader:
    tensors = [torch.from_numpy(x.astype(np.float32))]
    if y is not None:
        tensors.append(torch.from_numpy(y.astype(np.int64)))
    return DataLoader(
        TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle,
        drop_last=drop_last, num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )


@torch.no_grad()
def evaluate(model: nn.Module, x: np.ndarray, y: np.ndarray,
             *, device: torch.device, batch_size: int = 256) -> dict[str, float]:
    model.eval()
    preds = []
    loader = make_loader(x, None, batch_size=batch_size, shuffle=False, seed=0)
    for (signals,) in loader:
        preds.append(model(signals.to(device)).argmax(1).cpu().numpy())
    pred = np.concatenate(preds)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", labels=np.arange(6), zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
    }


def fit_classifier(model: nn.Module, train_x: np.ndarray, train_y: np.ndarray,
                   val_x: np.ndarray, val_y: np.ndarray, *, device: torch.device,
                   lr: float, weight_decay: float, batch_size: int, epochs: int,
                   patience: int, seed: int) -> tuple[nn.Module, dict[str, float]]:
    """Select checkpoint ONLY using validation macro-F1."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr, weight_decay=weight_decay,
    )
    loader = make_loader(train_x, train_y, batch_size=batch_size, shuffle=True, seed=seed)
    best = None
    best_score = -float("inf")
    remaining = patience
    history = []
    for epoch in range(epochs):
        model.train()
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
        scores = evaluate(model, val_x, val_y, device=device)
        history.append(scores["macro_f1"])
        if scores["macro_f1"] > best_score + 1e-7:
            best_score = scores["macro_f1"]
            best = deepcopy(model.state_dict())
            remaining = patience
        else:
            remaining -= 1
            if remaining == 0:
                break
    if best is None:
        raise RuntimeError("No valid supervised checkpoint")
    model.load_state_dict(best)
    scores = evaluate(model, val_x, val_y, device=device)
    scores.update(epochs_run=len(history), best_val_macro_f1=best_score)
    return model, scores


def fit_simclr(model: nn.Module, unlabeled_x: np.ndarray, *, device: torch.device,
               lr: float, weight_decay: float, batch_size: int, epochs: int,
               temperature: float, jitter_std: float, scaling_std: float,
               seed: int) -> tuple[nn.Module, list[float]]:
    """Fixed training budget; never tune the encoder with held-out test labels."""
    if len(unlabeled_x) < 2:
        raise ValueError("Contrastive pretraining requires at least two windows")
    model = model.to(device)
    loader = make_loader(
        unlabeled_x, None, batch_size=min(batch_size, len(unlabeled_x)),
        shuffle=True, seed=seed, drop_last=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    for _ in range(epochs):
        model.train()
        losses = []
        for (x,) in loader:
            x = x.to(device)
            optimizer.zero_grad(set_to_none=True)
            view1 = temporal_augment(x, jitter_std=jitter_std, scaling_std=scaling_std)
            view2 = temporal_augment(x, jitter_std=jitter_std, scaling_std=scaling_std)
            loss = ntxent_loss(model(view1), model(view2), temperature)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append(float(np.mean(losses)))
    return model, history

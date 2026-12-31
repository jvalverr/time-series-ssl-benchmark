"""UCI HAR signal loader, group-safe partitions, and training-only preprocessing."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

CHANNELS = tuple(
    f"{base}_{axis}"
    for base in ("body_acc", "body_gyro", "total_acc")
    for axis in ("x", "y", "z")
)


@dataclass(frozen=True)
class Partition:
    x: np.ndarray  # [N, 9, 128]
    y: np.ndarray  # [N], zero based
    subjects: np.ndarray  # [N]


@dataclass(frozen=True)
class DataBundle:
    train: Partition
    validation: Partition
    mean: np.ndarray  # [1, C, 1]
    std: np.ndarray
    test_subjects: np.ndarray  # metadata ONLY; no test signals/labels read


def load_partition(root: Path, split: str) -> Partition:
    """Read original inertial windows; NEVER use the 561 engineered features."""
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")
    folder = root / split / "Inertial Signals"
    signals = []
    for channel in CHANNELS:
        path = folder / f"{channel}_{split}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing original signal file: {path}")
        signals.append(np.loadtxt(path, dtype=np.float32, ndmin=2))
    x = np.stack(signals, axis=1).astype(np.float32)  # N,C,T
    y = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int64, ndmin=1) - 1
    subjects = np.loadtxt(root / split / f"subject_{split}.txt", dtype=np.int64, ndmin=1)
    if x.ndim != 3 or x.shape[1:] != (9, 128) or not (len(x) == len(y) == len(subjects)):
        raise ValueError("Unexpected UCI HAR shape or inconsistent row count")
    if not np.isfinite(x).all() or not np.isin(y, np.arange(6)).all():
        raise ValueError("Non-finite signals or invalid class IDs")
    return Partition(x, y, subjects)


def make_bundle(root: Path, *, split_seed: int, validation_fraction: float) -> DataBundle:
    original_train = load_partition(root, "train")
    # Read test subject identifiers only: test labels and signals stay sealed.
    test_subjects = np.loadtxt(root / "test" / "subject_test.txt", dtype=np.int64, ndmin=1)
    if np.intersect1d(original_train.subjects, test_subjects).size:
        raise ValueError("Official train/test participant leakage detected")

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=validation_fraction, random_state=split_seed
    )
    tr, va = next(
        splitter.split(original_train.x, original_train.y, groups=original_train.subjects)
    )
    train_subjects = original_train.subjects[tr]
    val_subjects = original_train.subjects[va]
    if np.intersect1d(train_subjects, val_subjects).size:
        raise AssertionError("Participant leakage across train and validation")
    if set(np.unique(original_train.y[tr])) != set(range(6)):
        raise ValueError("Training split must contain all six classes")
    if set(np.unique(original_train.y[va])) != set(range(6)):
        raise ValueError("Validation split must contain all six classes; change split_seed")

    # Fit channel normalization on TRAIN only (including unlabeled train windows).
    mean = original_train.x[tr].mean(axis=(0, 2), keepdims=True)
    std = original_train.x[tr].std(axis=(0, 2), keepdims=True).clip(min=1e-6)

    def select(indices: np.ndarray) -> Partition:
        x = (original_train.x[indices] - mean) / std
        return Partition(x.astype(np.float32), original_train.y[indices], original_train.subjects[indices])

    return DataBundle(select(tr), select(va), mean, std, np.unique(test_subjects))


def labeled_subset(labels: np.ndarray, fraction: float, *, seed: int) -> np.ndarray:
    """Exact-size, class-covering sample. Sample from training only; pair across methods."""
    if not (0 < fraction <= 1):
        raise ValueError("Label fraction must lie in (0,1]")
    n = len(labels)
    target = max(len(np.unique(labels)), int(round(n * fraction)))
    if target >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    chosen = [int(rng.choice(np.flatnonzero(labels == c))) for c in classes]
    remainder = np.setdiff1d(np.arange(n), np.array(chosen), assume_unique=True)
    chosen.extend(rng.choice(remainder, size=target - len(chosen), replace=False).tolist())
    return np.sort(np.asarray(chosen, dtype=np.int64))


def extract_features(x: np.ndarray) -> np.ndarray:
    """Deterministic baseline: per-channel mean, std, peak-to-peak and energy."""
    return np.concatenate(
        [x.mean(-1), x.std(-1), np.ptp(x, axis=-1), np.mean(x * x, axis=-1)], axis=1
    )

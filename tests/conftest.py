"""All tests rely on synthetic signals; no dataset download or held-out test labels."""
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def limited_cpu_threads():
    torch.set_num_threads(2)


@pytest.fixture
def uci_fixture(tmp_path: Path) -> Path:
    root = tmp_path / "UCI HAR Dataset"
    channel_names = [f"{base}_{axis}" for base in ("body_acc", "body_gyro", "total_acc")
                     for axis in ("x", "y", "z")]
    rng = np.random.default_rng(10)
    # Distinct training and test subjects; all six classes on every participant.
    for split, subject_ids in (("train", list(range(1, 9))), ("test", [9, 10])):
        n = len(subject_ids) * 12
        subjects = np.repeat(subject_ids, 12)
        labels = np.tile(np.repeat(np.arange(1, 7), 2), len(subject_ids))
        signal_dir = root / split / "Inertial Signals"
        signal_dir.mkdir(parents=True)
        t = np.linspace(0, 2 * np.pi, 128)
        for j, channel in enumerate(channel_names):
            signals = np.stack([
                (0.2 * labels[k] + np.sin(t * (1 + j / 5)) + rng.normal(0, .01, 128))
                for k in range(n)
            ])
            np.savetxt(signal_dir / f"{channel}_{split}.txt", signals, fmt="%.6f")
        np.savetxt(root / split / f"y_{split}.txt", labels, fmt="%d")
        np.savetxt(root / split / f"subject_{split}.txt", subjects, fmt="%d")
    return root

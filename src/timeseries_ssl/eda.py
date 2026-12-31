"""Training/validation-only descriptive analysis; never inspect final test labels."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import CHANNELS, make_bundle


def generate_eda(config: dict) -> Path:
    project = config["project"]
    bundle = make_bundle(
        Path(project["data_root"]), split_seed=project["split_seed"],
        validation_fraction=project["validation_fraction"],
    )
    folder = Path(project["output_dir"]) / "eda"
    folder.mkdir(parents=True, exist_ok=True)
    stats = {
        "train_windows": len(bundle.train.y),
        "validation_windows": len(bundle.validation.y),
        "train_class_counts": np.bincount(bundle.train.y, minlength=6).tolist(),
        "validation_class_counts": np.bincount(bundle.validation.y, minlength=6).tolist(),
        "train_participants": sorted(set(bundle.train.subjects.tolist())),
        "validation_participants": sorted(set(bundle.validation.subjects.tolist())),
        "test_data_accessed": False,
        "channels": list(CHANNELS),
        "window_shape": [9, 128],
    }
    (folder / "train_validation_summary.json").write_text(json.dumps(stats, indent=2))
    x = np.arange(6)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, stats["train_class_counts"], 0.4, label="Train")
    ax.bar(x + 0.2, stats["validation_class_counts"], 0.4, label="Validation")
    ax.set(xlabel="Activity class (zero-based)", ylabel="Windows", title="Participant-disjoint class distribution")
    ax.set_xticks(x)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Visualize one *training* window, not the official test series.
    fig, ax = plt.subplots(figsize=(9, 4))
    for channel in range(3):
        ax.plot(bundle.train.x[0, channel], label=CHANNELS[channel], alpha=0.8)
    ax.set(xlabel="Timestep", ylabel="Training-standardized amplitude",
           title="Example UCI HAR training window (illustration, not performance evidence)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "training_example.png", dpi=150)
    plt.close(fig)
    return folder

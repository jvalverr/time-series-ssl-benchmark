"""Phase A: paired-label-budget comparisons with sealed held-out test data."""
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import make_bundle, labeled_subset, extract_features
from .models import Classifier, ConvEncoder, SimCLR
from .training import set_seed, device_from_name, fit_classifier, fit_simclr
from .tracking import log_validation_row


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
            text=True, timeout=2,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return "uncommitted-or-unavailable"


def run_benchmark(config: dict) -> Path:
    p, m, t = config["project"], config["model"], config["training"]
    output = Path(p["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    bundle = make_bundle(
        Path(p["data_root"]), split_seed=int(p["split_seed"]),
        validation_fraction=float(p["validation_fraction"]),
    )
    device = device_from_name(str(t["device"]))
    manifest = {
        "dataset": "UCI HAR ORIGINAL inertial windows (not 561-feature table)",
        "data_root": str(p["data_root"]),
        "split_seed": p["split_seed"],
        "n_train": len(bundle.train.y),
        "n_validation": len(bundle.validation.y),
        "train_subjects": sorted(set(bundle.train.subjects.tolist())),
        "validation_subjects": sorted(set(bundle.validation.subjects.tolist())),
        "official_test_subjects_metadata_only": sorted(bundle.test_subjects.tolist()),
        "channel_mean": bundle.mean.ravel().tolist(),
        "channel_std": bundle.std.ravel().tolist(),
        "git_revision": git_revision(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sklearn": sklearn.__version__,
        "configuration": config,
        "held_out_test_status": "sealed; test signals and labels not read",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    row_path = output / "validation_runs.csv"
    columns = ["seed", "fraction_requested", "fraction_actual", "n_labeled", "method",
               "macro_f1", "accuracy", "epochs_run", "ssl_final_loss"]
    rows = []
    for seed in [int(x) for x in p["seeds"]]:
        # SSL sees ALL UNLABELED TRAIN windows, independent of labeled budget.
        set_seed(seed, deterministic=bool(t["deterministic"]))
        ssl = SimCLR(
            ConvEncoder(m["channels"], m["embedding_dim"]), m["projection_dim"]
        )
        ssl, ssl_history = fit_simclr(
            ssl, bundle.train.x, device=device, lr=t["lr"],
            weight_decay=t["weight_decay"], batch_size=t["batch_size"],
            epochs=t["ssl_epochs"], temperature=t["temperature"],
            jitter_std=t["jitter_std"], scaling_std=t["scaling_std"], seed=seed,
        )
        torch.save(ssl.encoder.cpu().state_dict(), output / f"encoder_ssl_seed_{seed}.pt")
        (output / f"ssl_loss_seed_{seed}.json").write_text(
            json.dumps(ssl_history), encoding="utf-8"
        )
        for fraction in [float(v) for v in p["label_fractions"]]:
            chosen = labeled_subset(bundle.train.y, fraction, seed=seed)
            x, y = bundle.train.x[chosen], bundle.train.y[chosen]
            actual_fraction = len(chosen) / len(bundle.train.y)
            subset_manifest = {
                "seed": seed,
                "fraction_requested": fraction,
                "fraction_actual": actual_fraction,
                "row_indices_in_train_partition": chosen.tolist(),
                "sha256_indices": hashlib.sha256(chosen.tobytes()).hexdigest(),
                "class_counts": np.bincount(y, minlength=6).tolist(),
                "subject_counts": {
                    str(int(group)): int(np.sum(bundle.train.subjects[chosen] == group))
                    for group in np.unique(bundle.train.subjects[chosen])
                },
            }
            (output / f"labeled_subset_seed_{seed}_fraction_{fraction:g}.json").write_text(
                json.dumps(subset_manifest, indent=2), encoding="utf-8"
            )

            # Classical baseline uses the same labeled examples, train-only features.
            classical = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=500, class_weight="balanced"),
            )
            classical.fit(extract_features(x), y)
            pred = classical.predict(extract_features(bundle.validation.x))
            rows.append({
                "seed": seed, "fraction_requested": fraction,
                "fraction_actual": actual_fraction, "n_labeled": len(chosen),
                "method": "feature_logreg", "macro_f1": float(f1_score(
                    bundle.validation.y, pred, average="macro", labels=np.arange(6), zero_division=0
                )), "accuracy": float(accuracy_score(bundle.validation.y, pred)),
                "epochs_run": 0, "ssl_final_loss": "",
            })

            for method in ("supervised_cnn", "random_linear_probe", "ssl_linear_probe", "ssl_finetune"):
                set_seed(seed, deterministic=bool(t["deterministic"]))
                if method.startswith("ssl_"):
                    encoder = ssl.encoder
                else:
                    encoder = ConvEncoder(m["channels"], m["embedding_dim"])
                frozen = method.endswith("linear_probe")
                model = Classifier(encoder, n_classes=m["classes"], freeze=frozen)
                epochs = (
                    t["supervised_epochs"] if method == "supervised_cnn"
                    else t["downstream_epochs"]
                )
                model, scores = fit_classifier(
                    model, x, y, bundle.validation.x, bundle.validation.y,
                    device=device, lr=t["lr"], weight_decay=t["weight_decay"],
                    batch_size=t["batch_size"], epochs=epochs,
                    patience=t["early_stopping_patience"], seed=seed,
                )
                rows.append({
                    "seed": seed, "fraction_requested": fraction,
                    "fraction_actual": actual_fraction, "n_labeled": len(chosen),
                    "method": method, "macro_f1": scores["macro_f1"],
                    "accuracy": scores["accuracy"], "epochs_run": scores["epochs_run"],
                    "ssl_final_loss": ssl_history[-1] if method.startswith("ssl_") else "",
                })
                if fraction == 1.0:
                    torch.save(model.cpu().state_dict(), output / f"{method}_seed_{seed}.pt")
            for row in rows[-5:]:
                log_validation_row(config, row)
            # Write after each budget so an interrupted run retains audited evidence.
            with row_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            print(f"seed={seed} labeled={len(chosen)}: validation rows saved")
    print(f"Validation experiments complete: {row_path}. HELD-OUT TEST NOT EVALUATED.")
    return row_path


def inspect_data(config: dict) -> dict:
    p = config["project"]
    d = make_bundle(Path(p["data_root"]), split_seed=p["split_seed"],
                    validation_fraction=p["validation_fraction"])
    return {
        "train_shape": list(d.train.x.shape),
        "validation_shape": list(d.validation.x.shape),
        "train_subjects": sorted(set(d.train.subjects.tolist())),
        "validation_subjects": sorted(set(d.validation.subjects.tolist())),
        "test_subjects_metadata_only": sorted(d.test_subjects.tolist()),
        "train_class_counts": np.bincount(d.train.y, minlength=6).tolist(),
        "validation_class_counts": np.bincount(d.validation.y, minlength=6).tolist(),
        "test_labels_read": False,
    }

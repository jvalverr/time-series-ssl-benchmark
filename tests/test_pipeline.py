from copy import deepcopy
import csv

from timeseries_ssl.experiments import run_benchmark
from timeseries_ssl.reporting import render_report
from timeseries_ssl.eda import generate_eda


def test_full_phase_a_smoke_with_synthetic_data(uci_fixture, tmp_path):
    cfg = {
        "project": {
            "data_root": str(uci_fixture), "output_dir": str(tmp_path / "results"),
            "split_seed": 2026, "validation_fraction": .25,
            "seeds": [17], "label_fractions": [.3],
        },
        "model": {"channels": 9, "classes": 6, "embedding_dim": 16, "projection_dim": 8},
        "training": {
            "device": "cpu", "deterministic": True, "batch_size": 16,
            "lr": .002, "weight_decay": .0001, "supervised_epochs": 2,
            "ssl_epochs": 2, "downstream_epochs": 2, "early_stopping_patience": 2,
            "temperature": .2, "jitter_std": .01, "scaling_std": .02,
        },
        "tracking": {"mlflow_enabled": False},
    }
    original = deepcopy(cfg)
    eda_folder = generate_eda(cfg)
    assert (eda_folder / "class_distribution.png").exists()
    csv_path = run_benchmark(cfg)
    assert cfg == original
    with csv_path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 5
    assert {r["method"] for r in rows} == {
        "feature_logreg", "supervised_cnn", "random_linear_probe",
        "ssl_linear_probe", "ssl_finetune",
    }
    report = render_report(csv_path.parent)
    assert "Validation Findings" in report.read_text()
    assert not (uci_fixture / "test" / "y_test.txt").read_text() == ""
    assert "HELD-OUT TEST" not in report.read_text()  # No test scores claimed.

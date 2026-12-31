"""Optional MLflow mirror of the immutable local CSV evidence."""


def log_validation_row(config: dict, row: dict) -> None:
    cfg = config.get("tracking", {})
    if not cfg.get("mlflow_enabled", False):
        return
    try:
        import mlflow
    except ImportError as error:
        raise RuntimeError("Enable tracking with: pip install -e '.[research]'") from error
    mlflow.set_tracking_uri(cfg["uri"])
    mlflow.set_experiment(cfg["experiment_name"])
    name = f"phaseA-{row['method']}-seed{row['seed']}-labels{row['fraction_requested']}"
    with mlflow.start_run(run_name=name):
        mlflow.log_params({
            "seed": row["seed"], "method": row["method"],
            "label_fraction": row["fraction_requested"],
            "n_labeled": row["n_labeled"], "dataset": "UCI HAR",
            "evaluation_split": "validation_group_disjoint",
        })
        mlflow.log_metrics({
            "validation_macro_f1": row["macro_f1"],
            "validation_accuracy": row["accuracy"],
        })

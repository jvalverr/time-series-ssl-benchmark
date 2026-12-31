"""Local-first entrypoint; optional MLflow/Hydra integrations never block core research."""
import argparse
import json
from pathlib import Path

import yaml

from .experiments import inspect_data, run_benchmark
from .eda import generate_eda
from .reporting import render_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Time-series SSL benchmark, Stage 1 Phase A")
    parser.add_argument("action", choices=("inspect", "eda", "benchmark", "report"))
    parser.add_argument("--config", default="configs/phase_a.yaml")
    args = parser.parse_args()
    with Path(args.config).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if args.action == "inspect":
        print(json.dumps(inspect_data(config), indent=2))
    elif args.action == "eda":
        print(generate_eda(config))
    elif args.action == "benchmark":
        print(run_benchmark(config))
    else:
        print(render_report(Path(config["project"]["output_dir"])))


if __name__ == "__main__":
    main()

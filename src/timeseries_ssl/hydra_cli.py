"""Optional Hydra CLI: python -m timeseries_ssl.hydra_cli action=inspect."""
import json
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from .experiments import inspect_data, run_benchmark
from .eda import generate_eda
from .reporting import render_report


@hydra.main(config_path="../../configs", config_name="phase_a", version_base=None)
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_container(cfg, resolve=True)
    action = config.get("action", "inspect")
    if action == "inspect":
        print(json.dumps(inspect_data(config), indent=2))
    elif action == "eda":
        print(generate_eda(config))
    elif action == "benchmark":
        run_benchmark(config)
    elif action == "report":
        print(render_report(Path(config["project"]["output_dir"])))
    else:
        raise ValueError(f"Unknown action: {action}")


if __name__ == "__main__":
    main()

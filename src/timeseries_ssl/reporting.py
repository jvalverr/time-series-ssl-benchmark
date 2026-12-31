"""Purely descriptive validation summaries; never label these as test performance."""
import csv
from collections import defaultdict
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render_report(output: Path) -> Path:
    file = output / "validation_runs.csv"
    with file.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("No validation runs to report")
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["fraction_requested"], r["method"])].append(float(r["macro_f1"]))
    lines = [
        "# Phase A — Validation Findings", "",
        "**Dataset:** UCI HAR | **Metric:** macro-F1 | **Split:** participant-disjoint", "",
        "> Validation-only results. The original held-out test was not evaluated.", "",
        "| Labeled fraction | Method | Mean macro-F1 | SD | Seeds |",
        "|---:|---|---:|---:|---:|",
    ]
    for (fraction, method), values in sorted(grouped.items()):
        sd = statistics.stdev(values) if len(values) > 1 else float("nan")
        lines.append(f"| {float(fraction):.0%} | {method} | {statistics.mean(values):.4f} | {sd:.4f} | {len(values)} |")
    lines += ["", "## Paired validation differences", "", 
        "| Fraction | Comparison | Mean delta macro-F1 | Paired seeds |",
        "|---:|---|---:|---:|",
    ]
    by_seed = {(r["fraction_requested"], r["seed"], r["method"]): float(r["macro_f1"])
               for r in rows}
    for fraction in sorted({r["fraction_requested"] for r in rows}):
        for left, right in (("ssl_finetune", "supervised_cnn"),
                            ("ssl_linear_probe", "random_linear_probe")):
            seeds = sorted({r["seed"] for r in rows if r["fraction_requested"] == fraction})
            differences = [by_seed[(fraction, s, left)] - by_seed[(fraction, s, right)]
                           for s in seeds if (fraction, s, left) in by_seed
                           and (fraction, s, right) in by_seed]
            if differences:
                lines.append(f"| {float(fraction):.0%} | {left} minus {right} | "
                             f"{statistics.mean(differences):+.4f} | {len(differences)} |")
    lines += [
        "", "## Interpretation", "",
        "Compare matched seeds and identical labeled subsets. Mean scores alone do not establish statistical significance.",
        "Inspect augmentations, participant composition and the difference between frozen probes and full fine-tuning.",
        "", "## Limitations", "",
        "- The test split is sealed until a pre-registered final evaluation.",
        "- Training-time and compute overhead are not incorporated into model selection in Stage 1.",
        "- Overlapping windows may create related instances and false negatives during contrastive training.",
        "- Validation participant count and training budgets limit generalizability.",
        "", "Results were generated programmatically; avoid editing numerical values by hand.",
    ]
    path = output / "validation_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 5))
    methods = sorted({method for _, method in grouped})
    for method in methods:
        fractions = sorted(float(f) for f, m in grouped if m == method)
        values = [statistics.mean(grouped[(str(f), method)]) for f in fractions]
        ax.plot([f * 100 for f in fractions], values, marker="o", label=method)
    ax.set(xlabel="Labeled training fraction (%)", ylabel="Validation macro-F1",
           title="UCI HAR label efficiency (validation only)")
    ax.set_xscale("log")
    ax.grid(alpha=0.25)
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output / "label_efficiency_validation.png", dpi=150)
    plt.close(fig)
    return path

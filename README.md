# Time-Series SSL Benchmark

**Reproducible self-supervised learning for multivariate time series — from controlled experiments to model serving.**

![Stage](https://img.shields.io/badge/Stage%201-Phase%20A-2563eb)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)
![Framework](https://img.shields.io/badge/Framework-PyTorch-ee4c2c)
![License](https://img.shields.io/badge/Code%20License-MIT-64748b)

> **Research question**  
> **When, why, and under which constraints does self-supervised pretraining outperform traditional supervised learning for time-series classification?**

**Time-Series SSL Benchmark** is an applied machine learning and engineering project that evaluates whether self-supervised learning (SSL) produces more useful representations when labeled data are scarce. The objective is **not to assume that SSL wins**, but to identify where it helps, where it fails, and what those gains cost.

The project has two delivery stages:

- **Stage 1 — Machine Learning:** rigorous supervised/SSL comparisons, label-efficiency analysis, reproducible experimentation, and cross-domain evaluation.
- **Stage 2 — API & Docker (planned):** model packaging, FastAPI inference, containerized execution, integration tests, and local performance benchmarking.

> **Current status — Stage 1 / Phase A:** The maintainer has completed a local UCI HAR execution across three random seeds and three labeled-data budgets. Eight automated tests passed. **Quantitative findings are awaiting review; no SSL superiority claim is made.** The official held-out test signals and labels were not evaluated.

## 1. Research roadmap

| Stage | Phase | Research or engineering goal | Status |
| :--- | :--- | :--- | :--- |
| **1 · Machine Learning** | **A — First SSL Benchmark** | UCI HAR, supervised baselines, Temporal SimCLR, linear probing, fine-tuning, and label efficiency | Local execution completed; findings under review |
| | **B — Comparative SSL** | Masked reconstruction, TS2Vec, augmentation and architecture ablations | Planned |
| | **C — Cross-Domain Validation** | PTB-XL, selected UEA/UCR datasets, group-safe evaluation, and a locked final-test protocol | Planned |
| **2 · API & Docker** | **D — Model Serving** | Export validated model bundles, implement FastAPI endpoints, build and test a CPU Docker image | Planned |
| | **E — Efficiency** | Latency, throughput, memory, model size, and quality–cost trade-offs | Planned |

**Release policy:** The first public release (`v0.1.0`) requires a complete, auditable Phase A benchmark and reviewed findings. A negative or inconclusive result is valid evidence; an unverified claim is not.

## 2. Datasets: selection rationale and characteristics

The benchmark starts with a small, interpretable sensor dataset, then expands to biomedical signals and heterogeneous classification tasks. This progression tests whether observations generalize beyond a single set of sensors, sampling conditions, and downstream labels.

| Dataset | Core characteristics | Why it was selected | Planned use |
| :--- | :--- | :--- | :--- |
| **[UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)** | **10,299** windows; **30** participants; **6** activities; **9** inertial channels × **128** time steps; **50 Hz** | Manageable local experiments; meaningful participant-disjoint evaluation; directly relevant to sensor representation learning | **Phase A · implemented** |
| **[PTB-XL](https://physionet.org/content/ptb-xl/1.0.2/)** | **21,837** ten-second ECG recordings; **12** leads; **18,885** patients; **100/500 Hz** versions; multilabel annotations | Tests whether SSL conclusions extend to more complex biomedical signals and patient-independent evaluation | **Phase C · planned** |
| **[UEA/UCR archives](https://www.timeseriesclassification.com/)** | Reference collections: **30** multivariate UEA and **128** univariate UCR datasets (2018 releases); tasks vary in channels, length, and class structure | Tests robustness of the methodology across diverse time-series problems instead of optimizing for one dataset | **Phase C · planned; subsets to be selected** |

### 2.1 Why UCI HAR first?

UCI HAR contains accelerometer and gyroscope signals recorded from smartphones worn during six daily activities. The provided windows span **2.56 seconds** (128 samples at 50 Hz), with **50% overlap**. The original experiments used a Samsung Galaxy S II, but **this project does not claim compatibility with any particular consumer device**.

Phase A deliberately uses the **original nine-channel inertial time series**, not the dataset's 561 precomputed statistical features. The model input is `[batch, 9, 128]`; labels correspond to **WALKING**, **WALKING_UPSTAIRS**, **WALKING_DOWNSTAIRS**, **SITTING**, **STANDING**, and **LAYING**.

The official train/test split separates participants. We further reserve validation participants **from the official training partition**, leaving the official test signals and labels sealed during Phase A. Overlapping windows and participant-level dependence remain explicit threats to validity.

### 2.2 Dataset acquisition — Phase A only

Run the following from the repository root **after installing dependencies in your active Python environment**:

```bash
python scripts/download_uci_har.py
```

The script downloads the official archive, displays its SHA-256 checksum, and extracts the expected original signal files to:

```text
data/raw/UCI HAR Dataset/
```

The downloader is opt-in. **No raw dataset is committed to Git**, and downloading UCI HAR does not install or download PTB-XL or UEA/UCR datasets. Those sources will have their own versioning, permission, and split procedures when their phases are implemented.

**Data-use note:** The current UCI catalogue identifies UCI HAR as **CC BY 4.0**, while some historical copies of the original archive contain different use-language. Verify the terms for the exact downloaded files and preserve attribution. See [Data Governance](docs/data_governance.md).

## 3. Experimental design — Phase A

### 3.1 Models and controls

| Approach | Training signal | What it tests |
| :--- | :--- | :--- |
| **Feature statistics + Logistic Regression** | Budgeted labeled windows | A transparent classical ML reference |
| **Supervised 1D-CNN** | Budgeted labeled windows | Deep learning trained from scratch |
| **Random encoder + linear probe** | No encoder pretraining | Whether learned SSL representations add information beyond a random feature map |
| **Temporal SimCLR + linear probe** | Unlabeled training windows; frozen encoder downstream | The standalone quality of learned embeddings |
| **Temporal SimCLR + fine-tuning** | Unlabeled pretraining, followed by budgeted labels | Whether SSL initialization improves end-to-end supervised adaptation |

The temporal SimCLR implementation uses a shared 1D-CNN encoder, a projection head, two augmented views, and a symmetric **NT-Xent/InfoNCE** objective. Initial augmentations are controlled jitter and channel-wise scaling. They are **assumptions about label-preserving transformations**, to be challenged through Phase B ablations.

### 3.2 Fair comparison protocol

- **Data isolation:** official test data remain sealed; validation and training participants are disjoint; channel normalization is fitted on training data only.
- **Labeled-data budgets:** nominal **1%, 10%, and 100%** of the Phase A training windows. The same sampled indices are reused across comparable methods within each seed; actual counts are logged.
- **Pretraining:** SSL sees training windows **without labels** and uses the same unlabeled pool regardless of downstream labeled budget.
- **Repeated runs:** seeds **17, 29, and 43**; individual scores, mean/SD, and paired validation differences are retained.
- **Primary outcome:** participant-held-out **validation macro-F1**. Accuracy and the learned-representation comparisons are complementary.
- **Compute accounting:** label efficiency is **not** computation efficiency. Pretraining costs must be included before making operational claims.

See the [Research Plan](docs/research_plan.md) and [Methodology](docs/methodology.md) for hypotheses, limitations, and protocol details.

## 4. Run Phase A locally

### 4.1 Install project dependencies into your existing environment

**Prerequisite:** Python **3.10+** with an already activated virtual or managed environment (for example, `venv`, Conda, or another environment manager). This README does not create a new environment for you.

```bash
python -m pip install -e ".[dev]"
```

**What this does:** `pip` reads `pyproject.toml`, installs the package in **editable mode** (`-e`), and resolves its declared runtime dependencies (including **PyTorch**, NumPy, scikit-learn, and PyYAML) plus the `dev` extras (**pytest** and **Ruff**). It is **not** an unconditional update of every installed package. Run it when setting up this repository in an environment or after changing the project's declared dependencies; editing Python source files does not normally require reinstalling an editable package.

Optional tools for tracking and configuration management:

```bash
python -m pip install -e ".[dev,research]"
```

Hydra and MLflow are optional; the main Phase A pipeline runs without them.

**Hardware:** local CPU execution is supported; CUDA is selected automatically when available. In the current implementation, `device: auto` selects **CPU on macOS without CUDA**; Apple Metal/MPS is **not automatically selected**. Distributed training is intentionally out of scope.

### 4.2 Reproduce the workflow

Each command has one clearly defined purpose. Execute them in this order, from the repository root:

| Step | Command | Expected outcome |
| :--- | :--- | :--- |
| **1 · Test** | `python -m pytest -q` | Synthetic-data unit and integration tests; no external dataset required |
| **2 · Acquire data** | `python scripts/download_uci_har.py` | Official UCI HAR files under `data/raw/` |
| **3 · Inspect** | `python -m timeseries_ssl.cli inspect --config configs/phase_a.yaml` | Partition shapes, subject IDs, class counts, and test-access indicator |
| **4 · Explore** | `python -m timeseries_ssl.cli eda --config configs/phase_a.yaml` | EDA outputs under `results/phase_a/eda/` |
| **5 · Benchmark** | `python -m timeseries_ssl.cli benchmark --config configs/phase_a.yaml` | Per-seed/per-budget validation results and audit artifacts |
| **6 · Report** | `python -m timeseries_ssl.cli report --config configs/phase_a.yaml` | Markdown validation summary and label-efficiency plot |

Alternatively, use the `Makefile` targets (`make test`, `make inspect`, `make eda`, `make benchmark`, `make report`) after the dependencies are installed.

### 4.3 Current local validation snapshot

The following is a **development-run summary supplied by the maintainer**, not a public claim about model performance:

| Check | Observed result |
| :--- | :--- |
| Automated tests | **8 passed** |
| Training windows | **5,559** × 9 channels × 128 time steps |
| Validation windows | **1,793** × 9 channels × 128 time steps |
| Distinct subjects | **16** training · **5** validation · **9** official test (metadata only) |
| Labeled training windows | **56**, **556**, and **5,559** per seed |
| Repeated experiment settings | **3 seeds × 3 label budgets** completed |
| Final test signals / labels | **Not read** |
| Validation report | Generated locally; **numerical interpretation pending** |

The execution demonstrates an operational pipeline, **not proof of SSL superiority**. Quantitative results should only be published after reviewing `validation_report.md`, the source rows, and experimental limitations.

## 5. Evidence and reproducibility

The benchmark produces the following local outputs:

| Artifact | Purpose |
| :--- | :--- |
| `results/phase_a/manifest.json` | Dataset split, normalization statistics, code revision, versions, configuration |
| `results/phase_a/labeled_subset_*.json` | Exact labeled indices, subject/class counts, subset checksums |
| `results/phase_a/validation_runs.csv` | Per-method, per-seed, per-budget validation metrics |
| `results/phase_a/validation_report.md` | Mean/SD and paired validation comparisons |
| `results/phase_a/label_efficiency_validation.png` | Validation macro-F1 vs. label budget |
| `results/phase_a/ssl_loss_*.json` | Contrastive pretraining loss traces |

`data/raw/`, experimental results, and checkpoints are ignored by Git by default. **Publish only reviewed, attributable summaries**, never raw source data or unverified model claims. The official held-out test remains reserved for a separately locked final protocol.

## 6. Stage 2 — API & Docker (planned)

After the research-stage models have been evaluated, the engineering stage will package a selected encoder and classifier with their **training-fitted preprocessing**, then provide:

- **FastAPI:** `/health`, `/models`, `/embed`, and `/predict` endpoints with validated input schemas.
- **Docker:** reproducible CPU-based model serving without cloud dependencies.
- **Verification:** tests for preprocessing/inference parity, API contracts, error handling, and container execution.
- **Efficiency:** local latency, throughput, memory, model size, and quality–cost trade-offs.

**Stage 2 is not implemented yet.** Its interfaces will be designed around the validated artifacts rather than added as a disconnected demonstration.

## 7. Repository structure

```text
time-series-ssl-benchmark/
├── README.md
├── pyproject.toml
├── configs/phase_a.yaml
├── docs/                      # Hypotheses, protocol, design decisions, provenance
├── src/timeseries_ssl/       # Data, encoders, SSL, training, evaluation, reporting
├── scripts/                  # Explicit dataset downloader
├── tests/                    # Dataset-free unit and integration tests
├── results/                  # Local/generated artifacts (Git-ignored)
└── .github/workflows/        # Automated quality checks
```

**Engineering documentation:** [Research Plan](docs/research_plan.md) · [Methodology](docs/methodology.md) · [Design Decisions](docs/design_decisions.md) · [Data Governance](docs/data_governance.md) · [Implementation Provenance](docs/implementation_provenance.md) · [Limitations](docs/limitations.md) · [Release Checklist](docs/release_checklist.md).

## 8. Scientific integrity and attribution

Every reported experiment must be traceable to its dataset version, split, seed, configuration, source revision, and evaluation method. Original implementations, adaptations of published methods, and external dependencies are documented separately. Negative results are findings, not failures to be hidden.

**Data sources:** [UCI HAR](https://doi.org/10.24432/C54S4K) · [PTB-XL](https://physionet.org/content/ptb-xl/1.0.2/) · [UEA/UCR](https://www.timeseriesclassification.com/).  
**Methodological references:** [SimCLR](https://arxiv.org/abs/2002.05709) · [TS2Vec](https://arxiv.org/abs/2106.10466).  
**Code license:** [MIT](LICENSE). Dataset and third-party implementation terms apply independently.

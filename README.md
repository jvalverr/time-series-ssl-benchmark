# Time-Series SSL Benchmark

**Self-supervised representation learning for multivariate time series — evaluated like an ML engineering system.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C) ![Stage%201](https://img.shields.io/badge/Stage%201-Phase%20A%20validation-227C62) ![Tests](https://img.shields.io/badge/Tests-8%20passed-227C62)

**Does pretraining on unlabeled time series produce better representations than training a classifier from scratch? If so, when does the improvement justify the extra training?**

Time-Series SSL Benchmark answers this question through controlled experiments on real sensor data, matched labeled-data budgets, inspectable PyTorch implementations, and reproducible evaluation. The project deliberately connects **model development and research-grade benchmarking (Stage 1)** with **model serving and efficiency engineering (Stage 2)**.

> **Phase A finding — validation only:** With 10% of the available training labels, Temporal SimCLR followed by fine-tuning achieved **0.9858 macro-F1**, versus **0.9867** for a supervised CNN trained from scratch. Pretraining was much more valuable for *frozen representations*: the SSL linear probe achieved **0.9146**, compared with **0.2698** for a random encoder. This is evidence of useful learned features, **not evidence of consistently better end-to-end classification**.

## Stage 1 — Machine Learning

### The problem: labels are expensive; sensor data is not

Wearables, smartphones, and industrial monitoring systems continuously generate multichannel temporal signals. Building predictive models from these streams is straightforward when high-quality annotations are abundant. In practice, collecting and validating labels may require human effort, domain experts, or constrained observation conditions. Self-supervised learning (SSL) offers a possible alternative: learn an encoder from unlabeled signals, then adapt it using a smaller labeled subset.

But an SSL model can also cost more to train, learn the wrong invariances, or offer little benefit over a well-tuned supervised baseline. **The engineering decision is therefore not whether SSL can be implemented, but under which data and deployment constraints it is worth using.**

We investigate three questions in the first stage: **(1)** Does SSL improve classification with fewer labels? **(2)** Are frozen SSL representations more informative than random features? **(3)** Do the findings hold across learning objectives, participants, and signal domains?

### Datasets: a deliberate progression

The benchmark starts with a compact, interpretable sensor task, then extends to more demanding domains. Each dataset has a specific evaluation purpose rather than being added for leaderboard coverage.

| Dataset | Signals and task | Why it belongs here | Status |
|---|---|---|---|
| **[UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)** | Smartphone inertial windows; **9 channels × 128 samples**, **50 Hz**; six-class activity recognition | Fast iteration on contrastive objectives, subject-independent evaluation, and label efficiency | **Phase A completed on validation** |
| **[PTB-XL](https://physionet.org/content/ptb-xl/)** | Approximately **21.8k** 12-lead, 10-second ECG recordings; multilabel classification | Test whether representation-learning conclusions survive a very different biomedical signal and patient-independent evaluation | Phase C planned |
| **[UEA/UCR archive](https://www.timeseriesclassification.com/)** | Heterogeneous time-series classification datasets | Assess sensitivity to signal length, channels, class structure, and domain | Phase C planned |

Only **UCI HAR** is used in the results below. PTB-XL and UEA/UCR are planned extensions; no results are claimed for them.

### Phase A: recognizing human activity from raw time series

The first prediction task is simple to explain and technically revealing: given **2.56 seconds of inertial signals**, predict whether a person is **walking, walking upstairs, walking downstairs, sitting, standing, or laying**.

We train on the **original nine channels** (body acceleration, body angular velocity, and total acceleration along the x/y/z axes), not the dataset's 561 precomputed features. The neural input has shape **`[batch, 9, 128]`**, and the target is one of six activity classes. This forces the neural models to learn temporal representations from the observations rather than benefit from previously engineered features.

#### What the data inspection revealed

The original dataset separates participants into training and test groups. We further divided the original training group into model-training and validation participants, without sharing participants across partitions. Normalization statistics are fitted using the model-training partition only.

| Partition | Windows | Participants | Use |
|---|---:|---:|---|
| **Training** | **5,559** | **16** | Supervised labels and unlabeled SSL pretraining |
| **Validation** | **1,793** | **5** | Checkpoint selection and method comparison |
| **Original held-out test** | Not loaded for Phase A | **9** | Reserved for final evaluation |

All six classes appear in the training and validation partitions. The least frequent training class is **walking downstairs (748 windows)**; the most frequent is **laying (1,056)**. The smaller validation partition contains between **238 and 351 windows per class**. These counts motivate reporting **macro-F1**, which weights classes equally.

![Training and validation activity distribution](docs/assets/phase_a_activity_distribution.png)

*Figure 1 — Class counts from the participant-disjoint Phase A data inspection. These are dataset observations, not model predictions.*

### Methodology: isolate the value of pretraining

Phase A compares **five approaches under matched labeled subsets**, deliberately including simple and untrained controls. The classical approach creates **36 statistical features** (mean, standard deviation, range, and energy for each channel); the neural approaches operate directly on raw temporal windows.

| Approach | Technical implementation | Decision it informs |
|---|---|---|
| **Feature statistics + logistic regression** | Standardized 36-dimensional feature vector with logistic regression | Can a lightweight baseline solve the task without deep learning? |
| **Supervised 1D-CNN** | Shared convolutional encoder and classification head | What does supervised training from scratch achieve? |
| **Random encoder + linear probe** | Frozen, untrained CNN encoder; train a linear head | Are pretrained embeddings better than random features? |
| **Temporal SimCLR + linear probe** | Contrastive pretraining; freeze encoder; train linear head | Did unlabeled training produce useful task information? |
| **Temporal SimCLR + fine-tuning** | Contrastive pretraining followed by end-to-end supervised adaptation | Does SSL initialization improve downstream classification? |

The **Temporal SimCLR** implementation uses two augmented views of each window, a shared 1D-CNN encoder, a projection head, and a symmetric **NT-Xent/InfoNCE** objective. The initial transformations are mild channel scaling and jitter. Their suitability is a *testable assumption*; augmentation ablations are scheduled for Phase B.

**Evaluation controls matter.** For each of **three random seeds (17, 29, 43)**, the benchmark pretrains one SSL encoder on **all 5,559 unlabeled training windows**. It then samples the **same labeled examples** for each downstream model at **1%, 10%, and 100%** of the training set (**56, 556, and 5,559 windows**). Supervised checkpoints are selected by validation macro-F1; the original held-out test signals and labels are not used. Experiment manifests record the dataset split, participant IDs, label-subset indices, configuration, environment, and Git revision.

This setup compares **label efficiency**, not equal compute budgets: SSL sees additional *unlabeled* examples and incurs pretraining cost. That cost is measured explicitly in Stage 2.

### Phase A results: learned representations, limited fine-tuning advantage

The benchmark completed **three seeds × three labeled-data budgets × five approaches**, producing **45 validation scores**. The table shows **mean ± standard deviation of macro-F1** across seeds. These are *validation/model-selection* results, not held-out test performance.

| Method | 1% labels | 10% labels | 100% labels |
|---|---:|---:|---:|
| **Supervised 1D-CNN** | **0.8887 ± 0.0694** | **0.9867 ± 0.0024** | 0.9858 ± 0.0024 |
| **SSL + fine-tuning** | 0.8359 ± 0.0405 | 0.9858 ± 0.0021 | **0.9878 ± 0.0010** |
| **SSL + linear probe** | 0.3751 ± 0.2204 | 0.9146 ± 0.0076 | 0.9642 ± 0.0116 |
| Random encoder + linear probe | 0.1787 ± 0.0506 | 0.2698 ± 0.0892 | 0.8692 ± 0.0203 |
| Statistical features + logistic regression | 0.8214 ± 0.0255 | 0.9045 ± 0.0168 | 0.8926 ± 0.0000 |

![Phase A validation macro-F1 across labeled-data budgets](docs/assets/phase_a_label_efficiency.png)

*Figure 2 — Label efficiency on participant-disjoint validation. The figure shows observed means, not statistical significance.*

**What the numbers mean.** With **1% labels**, the supervised CNN exceeds SSL fine-tuning by **0.0527 macro-F1** on average; pretraining does not rescue the lowest-label setting. With **10% labels**, the observed fine-tuning scores are nearly identical (**0.9867** supervised versus **0.9858** SSL). With **100%**, SSL is ahead by only **0.0020**. None of these comparisons supports a claim that SSL consistently improves end-to-end performance.

The contrastive encoder does, however, learn informative representations. At **10% labels**, the SSL linear probe improves on the frozen random-encoder baseline by **+0.6448 macro-F1** on average. That distinction matters: **better features do not necessarily translate into a better fully fine-tuned classifier** when the supervised task is already well learned. At **1%**, the SSL linear probe is unstable across seeds (**SD 0.2204**), motivating further work on positive-pair construction and augmentation sensitivity.

The observed scores also reflect validation-driven checkpoint selection and only **five validation participants**. They are useful for model development, but cannot establish statistical significance, a universal advantage, or deployment performance. The original test partition remains unused.

See the [complete Phase A validation report](docs/results/phase_a_validation_report.md) for every reported method/budget mean and paired difference.

### What comes next in Stage 1

**Phase B — Comparative SSL** adds masked-reconstruction pretraining and TS2Vec, then studies augmentations, representation dimensions, model capacity, and variance across seeds. The goal is to understand *why* different SSL objectives help or fail, not just compare peak metrics.

**Phase C — Cross-domain generalization** adapts the evaluation to **PTB-XL** and selected **UEA/UCR datasets** with task-appropriate metrics and group-safe splits. It tests how much of the Phase A conclusion is specific to smartphone activity signals.

## Stage 2 — API & Docker (planned)

Validated encoders and classifiers will be packaged into a **FastAPI inference service** and a **CPU-compatible Docker image**. The serving interface will expose predictions and embeddings, with explicit input schemas and consistent preprocessing. Integration tests will verify model loading and inference behavior.

The accompanying efficiency benchmark will report **latency, throughput, memory, model size, and quality–cost trade-offs**. This stage is intentionally separate from model selection: a better validation score is only part of the engineering decision.

## Engineering implementation

The repository is organized as a Python package, not a notebook-only experiment. The same encoder can be reused across supervised training, SSL pretraining, linear probing, fine-tuning, and later serving. Phase A was executed locally, and **8 automated tests passed**.

```text
src/timeseries_ssl/
  data.py          # Original inertial channels, participant splits, train-only normalization
  models.py        # Shared 1D-CNN, classifier head, SimCLR projection head
  ssl.py           # Temporal augmentations and symmetric NT-Xent loss
  training.py      # Training, checkpoint selection, and inference evaluation
  experiments.py   # Paired labeled subsets, manifests, benchmark orchestration
  eda.py           # Dataset exploration
  reporting.py     # Macro-F1 summaries, paired differences, result figures
  cli.py           # Command-line workflow
```

Experiment configuration lives in **`configs/phase_a.yaml`**. Automated checks use **pytest** and GitHub Actions; local run artifacts include split metadata, label-subset manifests, checkpoints, and validation scores. Reviewed summary assets live in **`docs/`**, while large downloaded datasets and generated checkpoints remain local.

### Reproduce Phase A

Run the following from the repository root **inside your existing Python environment** (Python 3.10+):

```bash
# Install this package in editable mode and resolve its declared development dependencies.
# This does not unconditionally upgrade unrelated installed packages.
python -m pip install -e ".[dev]"

# Verify model, data, and pipeline tests.
python -m pytest -q

# Download the original UCI HAR files to data/raw/ (not tracked by Git).
python scripts/download_uci_har.py

# Inspect participant separation and class coverage.
python -m timeseries_ssl.cli inspect --config configs/phase_a.yaml

# Generate exploratory plots.
python -m timeseries_ssl.cli eda --config configs/phase_a.yaml

# Run training and validation comparisons.
python -m timeseries_ssl.cli benchmark --config configs/phase_a.yaml

# Produce validation tables and figures.
python -m timeseries_ssl.cli report --config configs/phase_a.yaml
```

The default configuration selects **CUDA if available, otherwise CPU**; Apple MPS is **not automatically selected** by the current `device: auto` implementation. Downloaded UCI HAR data and generated checkpoints are **not distributed with this repository**.

For full protocol details, see the [research plan](docs/research_plan.md), [methodology](docs/methodology.md), and [design decisions](docs/design_decisions.md).

---

**Data:** [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) · [PTB-XL](https://physionet.org/content/ptb-xl/) · [UEA/UCR](https://www.timeseriesclassification.com/) · **Methods:** [SimCLR](https://arxiv.org/abs/2002.05709) · [TS2Vec](https://arxiv.org/abs/2106.10466) · **License:** [MIT](LICENSE)

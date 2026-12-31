# Experimental Methodology — Phase A

## 1. Evaluation estimand

The primary comparison is the **difference in validation macro-F1 at a fixed labeled-data budget** between supervised training from scratch and an encoder initialized through SSL and then fine-tuned. Frozen linear probes investigate representation quality separately; they are not equivalent to full supervised fine-tuning.

## 2. Separation of information

**Train subjects:** unlabeled pretraining; supervised training on sampled labeled windows; normalization fit. **Validation subjects:** downstream early stopping, model/hyperparameter selection, reporting. **Official test subjects:** untouched until Phase C, after model and protocol selection have been locked.

UCI HAR contains overlapping windows; participant-held-out partitioning is required to reduce subject leakage. This does not eliminate dependence among windows of the same participant or false negatives in contrastive batches. Window-level uncertainty cannot substitute for participant-level uncertainty.

## 3. Fairness controls

- Same labeled sample indices and training-validation participants for all methods at each seed/budget.
- Same CNN backbone for supervised, random probe, SSL probe and SSL fine-tuning.
- Separate fixed-epoch SSL training uses more data and extra compute; record and interpret this difference.
- Logistic regression operates on handcrafted channel statistics, making its inductive bias different; state that explicitly.
- Validation chooses checkpoints; report every run, not just the best.
- All training-only statistics must be derived without validation or official test signals.

## 4. Contrastive SSL implementation

Two perturbed versions of each training window are generated using mild channel-wise scaling and additive Gaussian noise. A shared 1D-CNN encoder and MLP projection head are optimized with **symmetric NT-Xent**. The diagonal is excluded and positive pairs are the two views of the same original window. Potential false negatives from overlapping, semantically similar windows are an explicit limitation. Projection head is removed for downstream tasks.

These augmentations are *assumptions about invariance*, not proven universal transformations; dedicated ablations are reserved for Phase B.

## 5. Model selection and reporting

Primary UCI HAR metric: macro-F1. Report accuracy secondarily; do not derive conclusions from raw accuracy only. Persist a row for each method × labeled budget × seed and generate the report programmatically. Mean/SD and paired differences summarize observed variability but do not by themselves establish statistical significance or out-of-domain generalization.

## 6. Environment and scope

Python and PyTorch on CPU or a single CUDA device. No distributed training. Optional Hydra configuration overrides and MLflow tracking. Model-serving API, Docker and efficiency profiling are Stage 2.

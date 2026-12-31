# Design Decision Record

Format: **Context → Alternatives → Decision → Rationale → Consequences / review trigger**.

### DDR-001 — Name and architecture
**Status:** Accepted. **Decision:** `time-series-ssl-benchmark`, two stages: ML research, then API/Docker. **Rationale:** Industrial R&D portfolio artifact, not a one-off tutorial. **Consequence:** serving follows validated research; no fake API results.

### DDR-002 — Original UCI HAR signals
**Status:** Accepted. **Alternatives:** original 9-channel windows vs. 561 handcrafted features. **Decision:** use [N,9,128] windows. **Rationale:** evaluate temporal representation learning directly. **Consequence:** more careful preprocessing and signal transformations.

### DDR-003 — Participant-disjoint validation
**Status:** Accepted. **Decision:** retain original held-out test subjects, split official training subjects into train/validation. **Rationale:** overlapping windows make row-wise random splitting invalid. **Consequence:** fewer validation groups; uncertainty must be acknowledged.

### DDR-004 — Shared compact 1D-CNN
**Status:** Accepted for Phase A. **Alternatives:** RNN/Transformer. **Decision:** CNN baseline and SSL encoder share architecture. **Rationale:** lightweight local experiments with a controlled backbone. **Review:** ablations and architecture swaps in Phase B.

### DDR-005 — Contrastive method first
**Status:** Accepted. **Decision:** SimCLR-style temporal augmentations + symmetric NT-Xent. **Rationale:** simple to implement, unit-test and compare with supervised learning. **Consequence:** augmentation choice and false negatives may affect conclusions.

### DDR-006 — Paired labeled subsets
**Status:** Accepted. **Decision:** same class-covering sampled training indices per seed and label fraction. **Rationale:** prevents arbitrary subset differences from confounding method comparisons. **Consequence:** record actual sample size and participant coverage.

### DDR-007 — Sealed final test
**Status:** Accepted. **Decision:** no Phase A access to official test labels/signals; defer final evaluation until a protocol lock in Phase C. **Rationale:** prevent iterative peeking and overstated generalization.

### DDR-008 — Tooling and deployment boundaries
**Status:** Accepted. **Decision:** local CLI + YAML config, optional Hydra/MLflow, synthetic-only CI. **Rationale:** core benchmark must work without hosted infrastructure. **Consequence:** optional tooling requires installation and separate verification. Docker and API remain Stage 2.

### DDR-009 — Public release gate
**Status:** Accepted. **Decision:** publish version v0.1.0 only after actual dataset runs, validation evidence, tests and provenance checks. **Rationale:** proof before claims. **Consequence:** v0.0.1 is a development scaffold.

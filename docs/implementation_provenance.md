# Implementation Provenance

**Purpose:** make clear which parts are original project implementations, which are adaptations of published algorithms, and which are dependencies.

| Component | Status | Attribution |
| --- | --- | --- |
| Dataset loader, participant-safe split, class-covering label sampler | New implementation in this project | Dataset schema from UCI HAR; scikit-learn group splitter |
| ConvEncoder, Classifier and train/evaluate loops | New implementation in this project | PyTorch APIs |
| Temporal augmentations and symmetric NT-Xent | New implementation based on established methods | SimCLR: Chen et al., 2020; temporal invariance assumptions documented |
| LogisticRegression baseline and feature standardization | Library implementation | scikit-learn |
| Future masked reconstruction / TS2Vec | Not implemented | Cite original papers and upstream repos when added |
| Hydra / MLflow integration | Optional project adapters | Third-party dependencies |

These files were authored for this project; no claim is made that SimCLR itself is a newly invented algorithm. Future external code must be explicitly identified and its license respected. Technical narrative and implementation ownership should remain traceable to actual commits and edits.

# Phase A Release Checklist (v0.1.0)

**Do not tag v0.1.0 merely because code compiles.** The release requires real-data evidence.

- [ ] Verify exact UCI HAR archive provenance, SHA256 and data usage terms.
- [ ] Run the UCI HAR inspection and EDA; verify 9×128 inputs and group-safe splits.
- [ ] Review actual class/group coverage of all 1%, 10%, and 100% label samples.
- [ ] Run the benchmark with declared seeds and documented device/runtime.
- [ ] Review class baselines, random encoder control, SSL pretraining curve and downstream comparisons.
- [ ] Re-run at least one configuration from a clean installation and verify near-identical results on matched environment.
- [ ] Run `pytest -q`, lint, and CI; fix failures.
- [ ] Produce validation-only tables, plots, paired differences and limitations.
- [ ] Confirm that no official test labels or signals have been read during model selection.
- [ ] Check references, third-party license notices and original-vs-adapted implementation claims.
- [ ] Update README status and release notes with **verified** observations and honest failure cases.
- [ ] Publish source, docs, non-sensitive result summaries and instructions; keep raw data, checkpoints and access tokens out of Git.

**Next:** Phase B methods and Phase C evaluation. Stage 2 API/Docker remains deliberately deferred.

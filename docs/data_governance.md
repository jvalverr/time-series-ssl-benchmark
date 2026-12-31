# Data Governance and Dataset Provenance

## UCI HAR source

- Official repository: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
- Dataset DOI: https://doi.org/10.24432/C54S4K
- Source format: 128-timestep windows across nine inertial channels, with activity and subject identifiers.
- Official train/test split: by participant. Validation is made only from official training subjects.

**License caution:** the current UCI website labels the dataset **CC BY 4.0**, but some historical README copies in the source archive state that commercial use is prohibited. Document the version retrieved, review the exact accompanying license text and seek clarification if needed before any nonresearch or commercial use. The project will not redistribute raw data, archives or derived participant-level signal collections.

The source downloader is opt-in. SHA256 is printed for the downloaded archive. Before public release, record the hash, retrieval date and source-license evidence in a project release record.

## Privacy and evaluation integrity

- Never commit raw dataset files, checkpoints derived from restricted data without reviewing terms, identifiers, or sensitive logs.
- Do not load official test labels or signals during Phase A; reading subject IDs to assert disjointness is permitted.
- Normalization fitted on training windows only.
- Label sampling performed on the training set only; sampled row indices, class and subject counts are recorded.
- Pretraining sees labels only as unaccessed metadata carried by dataset files; labels are never consumed by the SSL training routine.

## Future datasets

PTB-XL and UEA/UCR require separate license/terms review, acquisition logs, split rules, citations and dataset-specific security considerations. Their code is not implemented in Phase A.

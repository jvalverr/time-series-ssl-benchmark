# Limitations and Known Risks (before empirical evaluation)

- UCI HAR is a small dataset with strongly correlated, overlapping windows, not arbitrary continuous raw recordings.
- Group-held-out validation has a limited number of participants.
- Selecting a one-percent labeled sample may overrepresent some participants or fail to reflect realistic annotation costs.
- A fixed CNN backbone can favor some objectives over alternatives.
- Simple Gaussian noise and scaling are not guaranteed to preserve all activity distinctions.
- Contrastive negative samples may represent similar activities or overlapping original windows.
- SSL uses the full unlabeled training set and extra compute; it is not a compute-matched comparison.
- A mean over several training seeds measures only part of the uncertainty.
- Validation improvements do not imply held-out generalization or clinical utility.
- Training distributed models and production API/containers are outside Phase A.

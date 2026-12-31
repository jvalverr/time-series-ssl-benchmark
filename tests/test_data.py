import numpy as np
import pytest

from timeseries_ssl.data import make_bundle, labeled_subset, extract_features


def test_group_isolation_and_train_only_scaling(uci_fixture):
    d = make_bundle(uci_fixture, split_seed=2026, validation_fraction=0.25)
    assert d.train.x.shape[1:] == (9, 128)
    assert not set(d.train.subjects) & set(d.validation.subjects)
    assert not set(d.train.subjects) & set(d.test_subjects)
    assert not set(d.validation.subjects) & set(d.test_subjects)
    assert np.allclose(d.train.x.mean(axis=(0, 2)), 0, atol=1e-5)
    assert extract_features(d.train.x).shape == (len(d.train.y), 36)


def test_labeled_fraction_is_reproducible_and_class_covering():
    labels = np.tile(np.arange(6), 20)
    i = labeled_subset(labels, 0.1, seed=17)
    assert len(i) == 12
    assert set(labels[i]) == set(range(6))
    assert np.array_equal(i, labeled_subset(labels, 0.1, seed=17))
    assert len(labeled_subset(labels, 1.0, seed=17)) == 120
    with pytest.raises(ValueError):
        labeled_subset(labels, 0, seed=17)


def test_final_test_label_file_is_not_needed(uci_fixture):
    (uci_fixture / "test" / "y_test.txt").unlink()
    # Strict test sealing: no one can accidentally load the test labels.
    d = make_bundle(uci_fixture, split_seed=2026, validation_fraction=0.25)
    assert len(d.train.y) > 0

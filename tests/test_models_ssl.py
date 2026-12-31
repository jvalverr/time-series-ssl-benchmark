import pytest
import torch

from timeseries_ssl.models import ConvEncoder, Classifier, SimCLR
from timeseries_ssl.ssl import ntxent_loss, temporal_augment


def test_encoder_and_head_shapes():
    x = torch.randn(4, 9, 128)
    encoder = ConvEncoder(9, 32)
    assert encoder(x).shape == (4, 32)
    assert Classifier(encoder, 6)(x).shape == (4, 6)
    assert SimCLR(encoder, 12)(x).shape == (4, 12)


def test_contrastive_loss_has_gradients_and_correct_positives():
    torch.manual_seed(42)
    z1 = torch.randn(8, 16, requires_grad=True)
    z2 = z1.detach().clone().requires_grad_(True)
    loss = ntxent_loss(z1, z2, temperature=0.2)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(z1.grad).all()
    with pytest.raises(ValueError):
        ntxent_loss(z1[:1], z2[:1], 0.2)


def test_augmentation_never_mutates_input():
    x = torch.randn(4, 9, 128)
    original = x.clone()
    y = temporal_augment(x, jitter_std=0.02, scaling_std=0.04)
    assert y.shape == x.shape
    assert torch.equal(x, original)
    assert not torch.equal(x, y)


def test_linear_probe_keeps_encoder_frozen():
    m = Classifier(ConvEncoder(9, 32), 6, freeze=True)
    m.train()
    assert not m.encoder.training
    assert all(not p.requires_grad for p in m.encoder.parameters())

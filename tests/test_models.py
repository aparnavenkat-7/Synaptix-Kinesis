"""tests/test_models.py — Unit tests for Synaptix-Kinesis models."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
from src.slr.model import SLRTransformer, LightweightSLR, build_model


@pytest.fixture
def dummy_batch():
    return torch.randn(4, 120, 543 * 3)


class TestSLRTransformer:
    def test_output_shape(self, dummy_batch):
        model = SLRTransformer(n_classes=100)
        out = model(dummy_batch)
        assert out.shape == (4, 100)

    def test_different_class_counts(self, dummy_batch):
        for n in [10, 100, 263, 2000]:
            model = SLRTransformer(n_classes=n)
            out = model(dummy_batch)
            assert out.shape == (4, n)

    def test_single_sample(self):
        model = SLRTransformer(n_classes=50)
        x = torch.randn(1, 120, 543 * 3)
        out = model(x)
        assert out.shape == (1, 50)

    def test_no_nan_in_output(self, dummy_batch):
        model = SLRTransformer(n_classes=100)
        out = model(dummy_batch)
        assert not torch.isnan(out).any()

    def test_param_count_reasonable(self):
        model = SLRTransformer(n_classes=263, d_model=256, n_layers=4)
        n_params = sum(p.numel() for p in model.parameters())
        assert 1_000_000 < n_params < 50_000_000, f"Params out of range: {n_params}"

    def test_short_sequence(self):
        model = SLRTransformer(n_classes=100)
        x = torch.randn(2, 30, 543 * 3)  # short sequence
        out = model(x)
        assert out.shape == (2, 100)


class TestLightweightSLR:
    def test_output_shape(self, dummy_batch):
        model = LightweightSLR(n_classes=100)
        out = model(dummy_batch)
        assert out.shape == (4, 100)

    def test_no_nan(self, dummy_batch):
        model = LightweightSLR(n_classes=100)
        out = model(dummy_batch)
        assert not torch.isnan(out).any()

    def test_smaller_than_transformer(self, dummy_batch):
        transformer = SLRTransformer(n_classes=100)
        lstm = LightweightSLR(n_classes=100)
        assert sum(p.numel() for p in lstm.parameters()) < \
               sum(p.numel() for p in transformer.parameters())


class TestBuildModel:
    def test_build_transformer(self, dummy_batch):
        config = {"architecture": "transformer", "n_classes": 50, "n_layers": 2}
        model = build_model(config)
        out = model(dummy_batch)
        assert out.shape == (4, 50)

    def test_build_lstm(self, dummy_batch):
        config = {"architecture": "lstm", "n_classes": 50, "n_layers": 2}
        model = build_model(config)
        out = model(dummy_batch)
        assert out.shape == (4, 50)

    def test_unknown_architecture(self):
        with pytest.raises(ValueError):
            build_model({"architecture": "unknown", "n_classes": 10})

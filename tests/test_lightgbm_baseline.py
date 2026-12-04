"""Tests for the LightGBM Belady-imitator baseline (scalerl.baselines_lightgbm)."""

import numpy as np
import pytest

lgb = pytest.importorskip("lightgbm")

from scalerl.baselines_lightgbm import LightGBMBeladyImitator, LightGBMConfig


def test_lightgbm_importorskip():
    """Just confirms lightgbm is importable when installed."""
    assert lgb is not None


def test_lightgbm_fit_predict_roundtrip():
    cfg = LightGBMConfig(n_estimators=10, max_depth=3, random_state=42)
    model = LightGBMBeladyImitator(cfg)

    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, size=(200, 6))
    y = rng.integers(0, 4, size=200)

    model.fit(X, y)
    assert model._fitted

    for _ in range(10):
        obs = rng.normal(0, 1, size=6)
        action = model.get_action(obs, explore=False)
        assert 0 <= action < 4


def test_lightgbm_unfitted_raises():
    model = LightGBMBeladyImitator()
    with pytest.raises(RuntimeError):
        model.get_action(np.zeros(6), explore=False)


def test_lightgbm_learn_is_noop():
    model = LightGBMBeladyImitator()
    # Should not raise even though not fitted
    model.learn(np.zeros(6), 0, 1.0, np.zeros(6), False)
    model.decay_epsilon()


def test_lightgbm_save_load_roundtrip(tmp_path):
    cfg = LightGBMConfig(n_estimators=10, max_depth=3, random_state=42)
    model = LightGBMBeladyImitator(cfg)

    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, size=(100, 6))
    y = rng.integers(0, 4, size=100)
    model.fit(X, y)

    obs = np.array([0.5, 0.3, 0.1, 0.2, 0.4, 0.8])
    before = model.get_action(obs, explore=False)

    path = tmp_path / "lgb_model.txt"
    model.save(path)

    loaded = LightGBMBeladyImitator.from_file(path)
    after = loaded.get_action(obs, explore=False)
    assert after == before

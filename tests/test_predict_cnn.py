from __future__ import annotations

import subprocess
import sys
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from src import losses, train_cnn
from src import predict as prediction
from src.data import dataset, inputs
from src.models import cnn
from src.models.build import build_model


@pytest.fixture
def cnn_checkpoint(monkeypatch, tmp_path):
    raw, work = tmp_path / "images", tmp_path / "work"
    raw.mkdir()
    monkeypatch.setattr(dataset, "WORK", work)
    monkeypatch.setattr(inputs, "WORK", work)
    rng = np.random.default_rng(19)
    ids = ["photo_b", "photo_a", "photo_c"]
    for i, image_id in enumerate(ids):
        shape = (1000, 800, 3) if i % 2 else (800, 1000, 3)
        Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8)).save(raw / f"{image_id}.jpg")
    df = pd.DataFrame({"image_id": ids, "path": [str(raw / f"{i}.jpg") for i in ids]})
    dataset.build_cache(df, 768, workers=1)
    X = inputs.grey_table(df, 32, workers=1)
    batches = train_cnn.make_batches(X, np.array([0, 1]))
    cfg = {"data": {"kind": "grey", "pixel_size": 32},
           "model": {"type": "small_cnn", "widths": [4, 8], "norm": "batch", "dropout": 0.8,
                     "stem_stride": 2, "stem_kernel": 5, "pool": "avgmax"},
           "train": {"loss": "mse"}}
    torch.manual_seed(19)
    loss = losses.MSE(prior=0.8)
    model = build_model(cfg, (1, 32, 32), loss)
    with torch.no_grad():
        model.head.weight.copy_(torch.linspace(-0.3, 0.3, model.head.in_features).reshape(1, -1))
        model.features[0][1].running_mean.fill_(0.2)
    saved = {"config": cfg, "state_dict": model.state_dict(), "in_shape": (1, 32, 32),
             "loss_state": loss.state(), "scaler": batches.scaler}
    path = tmp_path / "cnn.pt"
    torch.save(saved, path)
    return cfg, path, raw, df, X, batches, model, loss, saved


def test_cnn_preprocessing_matches_training_including_quantised_padding(cnn_checkpoint):
    cfg, _, raw, df, X, batches, _, _, saved = cnn_checkpoint
    assert (X == 128).any()
    for i, image_id in enumerate(df["image_id"]):
        actual = prediction.preprocess(raw / f"{image_id}.jpg", cfg, saved)
        assert actual.shape == (1, 1, 32, 32) and actual.dtype == torch.float32
        torch.testing.assert_close(actual, batches.get(np.array([i]), "cpu"), rtol=0, atol=0)


def test_cnn_predictions_match_training_with_one_loss_activation(cnn_checkpoint, monkeypatch):
    cfg, path, raw, df, _, batches, model, loss, _ = cnn_checkpoint
    expected = train_cnn.predict(model, batches, np.arange(3), loss, "cpu")
    states = []
    original_forward = cnn.SmallCNN.forward

    def checked_forward(self, x):
        states.append((self.training, torch.is_grad_enabled(), any(p.requires_grad for p in self.parameters())))
        return original_forward(self, x)

    monkeypatch.setattr(cnn.SmallCNN, "forward", checked_forward)
    loaded = prediction.load_model(path, cfg)
    actual = [prediction.predict_one(loaded, raw / f"{i}.jpg", cfg) for i in df["image_id"]]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
    assert prediction.predict_one(loaded, raw / "photo_b.jpg", cfg) == actual[0]
    assert states and all(state == (False, False, False) for state in states)


def test_cnn_command_writes_ordered_submission(cnn_checkpoint, tmp_path):
    cfg, path, raw, _, _, batches, model, loss, _ = cnn_checkpoint
    cfg_path = tmp_path / "cnn.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    sample_path, out_path = tmp_path / "sample.csv", tmp_path / "predictions.csv"
    pd.DataFrame({"image_id": ["photo_c", "photo_b"], "usability": [0.0, 0.0]}).to_csv(sample_path, index=False)
    subprocess.run(
        [sys.executable, "-m", "src.predict", "--config", str(cfg_path), "--checkpoint", str(path),
         "--test-dir", str(raw), "--sample", str(sample_path), "--out", str(out_path)],
        capture_output=True, text=True, check=True,
    )
    actual = pd.read_csv(out_path)
    assert list(actual.columns) == ["image_id", "usability"]
    assert actual["image_id"].tolist() == ["photo_c", "photo_b"]
    assert actual["usability"].between(0, 1).all()
    expected = train_cnn.predict(model, batches, np.array([2, 0]), loss, "cpu")
    np.testing.assert_allclose(actual["usability"], expected, rtol=0, atol=1e-7)


def test_cnn_rejects_inconsistent_input_shape(cnn_checkpoint):
    cfg, path, _, _, _, _, _, _, saved = cnn_checkpoint
    saved["in_shape"] = (1, 64, 64)
    torch.save(saved, path)
    with pytest.raises(ValueError, match="input shape"):
        prediction.load_model(path, cfg)


def test_cnn_rejects_different_input_kind(cnn_checkpoint):
    cfg, path, *_ = cnn_checkpoint
    changed = deepcopy(cfg)
    changed["data"]["kind"] = "rgb"
    with pytest.raises(ValueError, match="must match the checkpoint"):
        prediction.load_model(path, changed)


@pytest.mark.parametrize("scale", [0.0, float("nan")])
def test_cnn_rejects_invalid_standardisation(cnn_checkpoint, scale):
    cfg, path, _, _, _, _, _, _, saved = cnn_checkpoint
    saved["scaler"]["scale"] = scale
    torch.save(saved, path)
    with pytest.raises(ValueError, match="standardisation"):
        prediction.load_model(path, cfg)


def test_cnn_preprocessing_without_standardisation(cnn_checkpoint):
    cfg, path, raw, _, X, _, _, _, saved = cnn_checkpoint
    saved["scaler"] = None
    torch.save(saved, path)
    loaded = prediction.load_model(path, cfg)
    actual = prediction.preprocess(raw / "photo_b.jpg", cfg, loaded.checkpoint)
    torch.testing.assert_close(actual, torch.from_numpy(X[:1]).float() / 255, rtol=0, atol=0)


def test_cnn_preprocessing_requires_checkpoint_statistics(cnn_checkpoint):
    cfg, _, raw, *_ = cnn_checkpoint
    with pytest.raises(ValueError, match="requires the loaded checkpoint"):
        prediction.preprocess(raw / "photo_b.jpg", cfg)

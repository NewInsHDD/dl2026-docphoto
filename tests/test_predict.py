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

from src import predict as prediction
from src import train
from src.data import dataset
from src.models.mlp import MLP


@pytest.fixture
def checkpoint(monkeypatch, tmp_path):
    raw = tmp_path / "images"
    raw.mkdir()
    monkeypatch.setattr(dataset, "WORK", tmp_path / "work")
    rng = np.random.default_rng(12)
    ids = ["photo_b", "photo_a", "photo_c"]
    for i, image_id in enumerate(ids):
        shape = (1000, 800, 3) if i % 2 else (800, 1000, 3)
        Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8)).save(raw / f"{image_id}.jpg")
    df = pd.DataFrame({"image_id": ids, "path": [str(raw / f"{i}.jpg") for i in ids]})
    dataset.build_cache(df, 768, workers=1)
    X = dataset.pixel_table(df, size=16, workers=1)
    scaler = train.Standardiser().fit(X)
    cfg = {"model": {"type": "mlp", "hidden": [8], "dropout": 0.8}, "data": {"pixel_size": 16}}
    torch.manual_seed(12)
    model = MLP(16 * 16, [8], dropout=0.8, prior=0.75)
    with torch.no_grad():
        model.head.weight.copy_(torch.linspace(-0.5, 0.5, 8).reshape(1, -1))
    path = tmp_path / "model.pt"
    torch.save({"config": cfg, "in_dim": 16 * 16, "state_dict": model.state_dict(),
                "scaler_mean": scaler.mean, "scaler_scale": scaler.scale}, path)
    return cfg, path, raw, df, X, scaler, model


def test_preprocessing_matches_training_cache_for_new_images(checkpoint):
    cfg, _, raw, df, X, _, _ = checkpoint
    for i, image_id in enumerate(df["image_id"]):
        np.testing.assert_array_equal(prediction.preprocess(raw / f"{image_id}.jpg", cfg), X[i])


def test_checkpoint_predictions_match_training_and_disable_dropout(checkpoint, monkeypatch):
    cfg, path, raw, df, X, scaler, model = checkpoint
    expected = train.predict(model, torch.from_numpy(scaler.transform(X)))
    states = []
    original_forward = MLP.forward

    def checked_forward(self, x):
        states.append((self.training, torch.is_grad_enabled(), any(p.requires_grad for p in self.parameters())))
        return original_forward(self, x)

    monkeypatch.setattr(MLP, "forward", checked_forward)
    loaded = prediction.load_model(path, cfg)
    actual = [prediction.predict_one(loaded, raw / f"{i}.jpg", cfg) for i in df["image_id"]]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
    assert prediction.predict_one(loaded, raw / "photo_b.jpg", cfg) == actual[0]
    assert states and all(state == (False, False, False) for state in states)


@pytest.mark.parametrize("section,key,value", [
    ("data", "pixel_size", 32),
    ("model", "hidden", [99]),
    ("model", "dropout", 0.1),
])
def test_rejects_config_that_would_change_checkpoint_inference(checkpoint, section, key, value):
    cfg, path, *_ = checkpoint
    changed = deepcopy(cfg)
    changed[section][key] = value
    with pytest.raises(ValueError, match="must match the checkpoint"):
        prediction.load_model(path, changed)


@pytest.mark.parametrize("field,value", [("scaler_scale", 0.0), ("scaler_mean", float("nan"))])
def test_rejects_invalid_saved_standardisation(checkpoint, field, value):
    cfg, path, *_ = checkpoint
    saved = torch.load(path, weights_only=False)
    saved[field] = value
    torch.save(saved, path)
    with pytest.raises(ValueError, match="standardisation"):
        prediction.load_model(path, cfg)


def test_non_finite_prediction_is_an_error(checkpoint):
    cfg, _, raw, *_ = checkpoint
    with pytest.raises(ValueError, match="non-finite prediction"):
        prediction.predict_one(lambda x: float("nan"), raw / "photo_b.jpg", cfg)


def test_command_writes_sample_ids_in_order_with_matching_predictions(checkpoint, tmp_path):
    cfg, path, raw, _, X, scaler, model = checkpoint
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    sample = pd.DataFrame({"image_id": ["photo_c", "photo_b"], "usability": [0.0, 0.0]})
    sample_path, out_path = tmp_path / "sample.csv", tmp_path / "submission.csv"
    sample.to_csv(sample_path, index=False)
    completed = subprocess.run(
        [sys.executable, "-m", "src.predict", "--config", str(cfg_path), "--checkpoint", str(path),
         "--test-dir", str(raw), "--sample", str(sample_path), "--out", str(out_path)],
        capture_output=True, text=True, check=True,
    )
    assert "wrote 2 rows" in completed.stdout
    result = pd.read_csv(out_path)
    assert list(result.columns) == ["image_id", "usability"]
    assert result["image_id"].tolist() == sample["image_id"].tolist()
    assert result["image_id"].is_unique and result["usability"].between(0, 1).all()
    expected = train.predict(model, torch.from_numpy(scaler.transform(X[[2, 0]])))
    np.testing.assert_allclose(result["usability"], expected, rtol=0, atol=1e-7)

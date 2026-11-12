from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch

from src import train
from src.data.splits import build_splits
from src.evaluate import rmse


@pytest.fixture
def experiment(monkeypatch, tmp_path):
    monkeypatch.setattr(train.config, "ROOT", tmp_path)
    for name in ("init_run", "log_metrics", "log_checkpoint", "finish"):
        monkeypatch.setattr(train.tracking, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(train.tracking, "run_url", lambda: None)
    rng = np.random.default_rng(8)
    X = rng.normal(size=(48, 4)).astype(np.float32)
    df = pd.DataFrame({
        "group_strict": np.repeat(np.arange(6), 8),
        "usability": rng.uniform(0.1, 0.9, 48),
        "eval_ok": np.tile([0, 1, 1, 1, 1, 1, 1, 1], 6),
    }, index=np.arange(48) + 100)
    cfg = {
        "name": "early_stopping_test",
        "seed": 42,
        "split": {"group_column": "group_strict", "val_fraction": 0.2, "seed": 3},
        "model": {"hidden": [4], "dropout": 0.2},
        "train": {
            "epochs": 8, "batch_size": 8, "lr": 0.001, "weight_decay": 0.0001,
            "early_stopping": {"val_fraction": 0.2, "seed": 3, "patience": 2, "min_delta": 0.0},
        },
    }
    train_idx, val_idx = build_splits(df)
    return cfg, X, df, train_idx, val_idx


@pytest.mark.parametrize("scores,min_delta,best_epoch,epochs_ran", [
    ([0.4, 0.1, 0.2, 0.3], 0.0, 2, 4),
    ([0.4, 0.39, 0.38], 0.05, 1, 3),
])
def test_restores_selected_weights_and_scores_outer_validation_once(
    experiment, monkeypatch, scores, min_delta, best_epoch, epochs_ran
):
    cfg, X, df, train_idx, val_idx = experiment
    cfg["train"]["early_stopping"]["min_delta"] = min_delta
    monitored = []
    errors = iter(scores)
    steps = 0

    def fake_epoch(model, *args):
        nonlocal steps
        steps += 1
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(steps / 10)
        return 0.01

    def monitor(model, inputs, targets, ok):
        monitored.append((targets.copy(), ok.copy()))
        return next(errors)

    monkeypatch.setattr(train, "train_epoch", fake_epoch)
    monkeypatch.setattr(train, "validate", monitor)
    result = train.train_mlp(cfg, X, df, train_idx, val_idx, device="cpu", log=lambda *args: None)
    assert result["best_epoch"] == best_epoch
    assert result["epochs_ran"] == epochs_ran
    assert list(result["history"]["stop_rmse"]) == scores
    assert "val_rmse" not in result["history"]
    assert list(result["snapshots"]) == [best_epoch]
    for parameter in result["model"].parameters():
        torch.testing.assert_close(parameter, torch.full_like(parameter, best_epoch / 10))

    fitting, stopping = result["train_index"], result["stop_index"]
    groups = [set(df.iloc[idx]["group_strict"]) for idx in (fitting, stopping, val_idx)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert set(fitting) | set(stopping) == set(train_idx)
    assert not set(fitting) & set(stopping)
    assert len(monitored) == epochs_ran
    for targets, ok in monitored:
        np.testing.assert_array_equal(targets, df.iloc[stopping]["usability"])
        np.testing.assert_array_equal(ok, df.iloc[stopping]["eval_ok"].to_numpy() == 1)

    saved = torch.load(result["checkpoint"], weights_only=False)
    assert saved["epoch"] == best_epoch
    assert saved["scaler_mean"] == float(X[fitting].mean())
    assert saved["scaler_scale"] == float(X[fitting].std()) + 1e-8
    for name, value in result["model"].state_dict().items():
        torch.testing.assert_close(saved["state_dict"][name], value)
    transformed = (X[val_idx] - saved["scaler_mean"]) / saved["scaler_scale"]
    np.testing.assert_array_equal(
        result["val_pred"], train.predict(result["model"], torch.from_numpy(transformed))
    )
    ok = result["ok"]
    assert result["val_rmse"] == rmse(df.iloc[val_idx]["usability"].to_numpy()[ok], result["val_pred"][ok])
    assert saved["val_rmse"] == result["val_rmse"]


def test_outer_images_and_labels_cannot_change_training_or_epoch_selection(experiment):
    cfg, X, df, train_idx, val_idx = experiment
    first = train.train_mlp(cfg, X, df, train_idx, val_idx, device="cpu", log=lambda *args: None)
    changed_df, changed_X = df.copy(), X.copy()
    changed_df.loc[changed_df.index[val_idx], "usability"] = 0.0
    changed_X[val_idx] += 100
    second_cfg = deepcopy(cfg)
    second_cfg["name"] = "changed_outer_validation"
    second = train.train_mlp(
        second_cfg, changed_X, changed_df, train_idx, val_idx, device="cpu", log=lambda *args: None
    )
    assert first["best_epoch"] == second["best_epoch"]
    assert first["epochs_ran"] == second["epochs_ran"]
    np.testing.assert_array_equal(first["history"]["stop_rmse"], second["history"]["stop_rmse"])
    for name, value in first["model"].state_dict().items():
        torch.testing.assert_close(value, second["model"].state_dict()[name], rtol=0, atol=0)
    assert first["val_rmse"] != second["val_rmse"]


def test_original_config_keeps_fixed_epoch_training_and_validation_history(experiment):
    cfg, X, df, train_idx, val_idx = experiment
    del cfg["train"]["early_stopping"]
    cfg["train"]["epochs"] = 2
    result = train.train_mlp(cfg, X, df, train_idx, val_idx, device="cpu", log=lambda *args: None)
    assert result["epochs_ran"] == result["best_epoch"] == 2
    assert list(result["snapshots"]) == [1, 2]
    assert "val_rmse" in result["history"] and "stop_rmse" not in result["history"]
    assert result["val_rmse"] == result["history"]["val_rmse"].iloc[-1]
    np.testing.assert_array_equal(result["train_index"], train_idx)
    assert not len(result["stop_index"])


def test_stopping_split_requires_scoreable_photographs(experiment):
    cfg, X, df, train_idx, val_idx = experiment
    df.loc[df.index[train_idx], "eval_ok"] = 0
    with pytest.raises(ValueError, match="no scoreable"):
        train.train_mlp(cfg, X, df, train_idx, val_idx, device="cpu", log=lambda *args: None)

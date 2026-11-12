from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src import duration_experiment as experiment
from src import losses, train_cnn
from src.data.splits import build_splits
from src.evaluate import rmse
from src.models.build import build_model


def test_duration_report_uses_fixed_epochs_matching_rows_and_page_bootstrap(monkeypatch, tmp_path):
    monkeypatch.setattr(experiment.config, "ROOT", tmp_path)
    df = pd.DataFrame({"image_id": [f"photo_{i}" for i in range(8)], "usability": [0.8, 0.0] * 4,
                       "group_strict": np.repeat(np.arange(4), 2), "page_id": np.arange(8),
                       "eval_ok": [1, 0] * 4})
    X = np.broadcast_to(np.arange(8, dtype=np.uint8)[:, None, None, None] * 20 + 30,
                        (8, 1, 768, 768)).copy()
    cfg = {"name": "reference", "seed": 42, "data": {"kind": "grey", "pixel_size": 768},
           "split": {"group_column": "group_strict", "val_fraction": 0.2, "seed": 3},
           "model": {"type": "small_cnn", "widths": [2], "norm": "none", "dropout": 0.0,
                     "stem_stride": 16, "stem_kernel": 3, "pool": "avgmax"},
           "train": {"epochs": 8, "augment": "safe", "select": "last", "lr": 0.002,
                     "log_checkpoint": False}, "wandb": {"project": "test-project", "tags": []}}
    train_idx, val_idx = build_splits(df)
    batches = train_cnn.make_batches(X, train_idx)
    loss = losses.MSE(prior=0.5)

    def constant_model(probability):
        model = build_model(cfg, (1, 768, 768), loss)
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.fill_(float(torch.logit(torch.tensor(probability))))
        return model

    model = constant_model(0.5)
    p = train_cnn.predict(model, batches, val_idx, loss, "cpu")
    ok = df.iloc[val_idx]["eval_ok"].to_numpy() == 1
    reference_path = tmp_path / "reference.pt"
    torch.save({"config": cfg, "state_dict": model.state_dict(), "in_shape": (1, 768, 768),
                "loss_state": loss.state(), "scaler": batches.scaler,
                "val_rmse": rmse(df.iloc[val_idx]["usability"].to_numpy()[ok], p[ok])}, reference_path)
    paths = []
    for epochs in (12, 16):
        variant = deepcopy(cfg)
        variant["name"] = f"duration_{epochs}"
        variant["train"].update(epochs=epochs, log_checkpoint=True)
        variant["split"]["strategy"] = "by_group"
        path = tmp_path / f"duration_{epochs}.yaml"
        path.write_text(yaml.safe_dump(variant), encoding="utf-8")
        paths.append(path)
    monkeypatch.setattr(experiment, "load_table", lambda: df)
    monkeypatch.setattr(experiment, "load_inputs", lambda *args: X)
    trained = []

    def fake_train(variant, data, table, tr, va, **kwargs):
        epochs = variant["train"]["epochs"]
        trained.append(epochs)
        assert variant["train"]["select"] == "last" and variant["train"]["augment"] == "safe"
        assert kwargs["group"] == experiment.GROUP
        np.testing.assert_array_equal(tr, train_idx)
        np.testing.assert_array_equal(va, val_idx)
        model = constant_model(0.7 if epochs == 12 else 0.6)
        pred = train_cnn.predict(model, batches, va, loss, "cpu")
        score = rmse(df.iloc[va]["usability"].to_numpy()[ok], pred[ok])
        validation = (np.linspace(0.35, score, epochs) if epochs == 12
                      else np.interp(np.arange(1, 17), [1, 8, 16], [0.35, 0.1, score]))
        history = pd.DataFrame({"epoch": np.arange(1, epochs + 1), "val_rmse": validation,
                                "train_rmse": np.linspace(0.3, 0.05, epochs)})
        checkpoint = tmp_path / f"duration_{epochs}.pt"
        torch.save(model.state_dict(), checkpoint)
        return {"history": history, "model": model, "loss": loss, "val_pred": pred,
                "checkpoint": checkpoint, "url": f"test-run-{epochs}"}

    monkeypatch.setattr(experiment.train_cnn, "train_model", fake_train)
    for name in ("init_run", "log_table", "log_figure", "log_metrics", "log_checkpoint", "finish"):
        monkeypatch.setattr(experiment.tracking, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(experiment.tracking, "run_url", lambda: "test-comparison")
    report = experiment.run_experiment(paths, reference_path, device="cpu")
    assert trained == [12, 16]
    assert report["rows"]["scoreable_validation"] == 1
    np.testing.assert_allclose([r["val_rmse"] for r in report["scores"]], [0.3, 0.1, 0.2], atol=1e-7)
    np.testing.assert_allclose([r["train_eval_rmse"] for r in report["scores"]], [0.3, 0.1, 0.2], atol=1e-7)
    assert report["diagnostics"][16]["minimum_val_epoch"] == 8
    assert report["diagnostics"][16]["last_val_minus_minimum"] == pytest.approx(0.1, abs=1e-7)
    paired = {r["comparison"]: r for r in report["page_bootstrap"]}
    assert paired["16 minus 12"]["diff"] == pytest.approx(0.1, abs=1e-7)
    assert paired["16 minus 12"]["pages"] == 1
    assert paired["16 minus 12"]["lo"] == pytest.approx(paired["16 minus 12"]["hi"])
    out = tmp_path / "data" / "work" / "lab4_duration_comparison"
    assert (out / "learning_curves.png").stat().st_size > 0
    assert len(pd.read_csv(out / "history_12.csv")) == 12
    assert len(pd.read_csv(out / "history_16.csv")) == 16
    stored = json.loads((out / "results.json").read_text())
    assert stored["comparison_run"] == "test-comparison"
    assert stored["reference"]["sha256"] == report["reference"]["sha256"]

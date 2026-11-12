from __future__ import annotations

import json
from copy import deepcopy

import cv2
import joblib
import numpy as np
import pandas as pd
import pytest

from src import baseline_experiment
from src.data import dataset
from src.evaluate import rmse
from src.features import handcrafted
from src.models.baseline import predict_baseline


@pytest.fixture
def tracking_calls(monkeypatch):
    calls = {"runs": [], "metrics": [], "tables": [], "checkpoints": [], "finished": []}
    monkeypatch.setattr(baseline_experiment.tracking, "init_run",
                        lambda cfg, **kwargs: calls["runs"].append((deepcopy(cfg), kwargs)))
    monkeypatch.setattr(baseline_experiment.tracking, "log_metrics", calls["metrics"].append)
    monkeypatch.setattr(baseline_experiment.tracking, "log_table",
                        lambda key, frame: calls["tables"].append((key, frame.copy())))
    monkeypatch.setattr(baseline_experiment.tracking, "log_checkpoint",
                        lambda path, name, metadata: calls["checkpoints"].append((path, name, metadata)))
    monkeypatch.setattr(baseline_experiment.tracking, "run_url", lambda: f"test-run-{len(calls['runs'])}")
    monkeypatch.setattr(baseline_experiment.tracking, "finish", lambda: calls["finished"].append(True))
    return calls


def text_page() -> np.ndarray:
    gray = np.full((128, 192), 230, dtype=np.uint8)
    for y in (30, 60, 90):
        cv2.putText(gray, "ABCD 1234", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 30, 1, cv2.LINE_AA)
    return gray


def test_short_strokes_lose_sharpness_when_blurred():
    gray = text_page()
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2)
    sharp = handcrafted.text_stroke_sharpness(gray)
    assert sharp > handcrafted.text_stroke_sharpness(blurred) > 0


def test_blank_margins_do_not_dilute_stroke_sharpness():
    gray = text_page()
    padded = cv2.copyMakeBorder(gray, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=230)
    assert handcrafted.text_stroke_sharpness(padded) == pytest.approx(
        handcrafted.text_stroke_sharpness(gray), rel=0, abs=1e-10
    )


@pytest.mark.parametrize("background", [0, 128, 255])
def test_blank_pages_have_no_stroke_sharpness(background):
    assert handcrafted.text_stroke_sharpness(np.full((128, 192), background, dtype=np.uint8)) == 0.0


def test_long_table_lines_do_not_supply_text_sharpness():
    blank = np.full((128, 192), 230, dtype=np.uint8)
    cv2.line(blank, (0, 115), (191, 115), 30, 1)
    cv2.line(blank, (182, 0), (182, 127), 30, 1)
    assert handcrafted.text_stroke_sharpness(blank) == 0.0
    with_lines = np.minimum(text_page(), blank)
    assert handcrafted.text_stroke_sharpness(with_lines) == pytest.approx(
        handcrafted.text_stroke_sharpness(text_page()), rel=0, abs=1e-10
    )


def test_feature_is_optional_and_preserves_the_original_seven(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset, "WORK", tmp_path)
    cache = dataset.cache_dir(768)
    cache.mkdir()
    gray = cv2.copyMakeBorder(text_page(), 192, 192, 288, 288, cv2.BORDER_CONSTANT, value=230)
    cv2.imwrite(str(cache / "example.jpg"), gray)
    df = pd.DataFrame({"image_id": ["example"]}, index=[17])
    original = handcrafted.feature_table(df, workers=1)
    extended = handcrafted.feature_table(df, workers=1, include_extra=True)
    assert len(handcrafted.FEATURES) == len(original.columns) == 7
    assert len(extended.columns) == 8
    pd.testing.assert_frame_equal(original, extended[list(original.columns)])
    single = handcrafted.features_of_image(str(cache / "example.jpg"), include_extra=True)
    assert single == extended.iloc[0].to_dict()


def test_experiment_saves_reproducible_models_and_scores_only_eligible_rows(monkeypatch, tmp_path, tracking_calls):
    monkeypatch.setattr(baseline_experiment.config, "ROOT", tmp_path)
    monkeypatch.setattr(dataset, "WORK", tmp_path / "data" / "work")
    raw = tmp_path / "data" / "raw"
    images = raw / "train"
    images.mkdir(parents=True)
    ids = [f"image_{i}" for i in range(8)]
    for i, image_id in enumerate(ids):
        cv2.imwrite(str(images / f"{image_id}.jpg"), cv2.GaussianBlur(text_page(), (3, 3), i / 5 + 0.1))
    df = pd.DataFrame({"image_id": ids, "usability": [0.8, 0.0] * 4,
                       "group_strict": np.repeat(np.arange(4), 2), "page_id": np.arange(8),
                       "family": ["table"] * 8, "eval_ok": [1, 0] * 4})
    df.to_csv(raw / "train.csv", index=False)
    cfg = {"name": "feature_test", "seed": 42,
           "data": {"labels": "data/raw/train.csv", "images": "data/raw/train", "feature_size": 768},
           "split": {"strategy": "by_group", "group_column": "group_strict", "val_fraction": 0.2, "seed": 3},
           "model": {"type": "gradient_boosting"},
           "features": {"extra": "text_stroke_sharpness"},
           "evaluation": {"bootstrap_samples": 20, "bootstrap_seed": 0},
           "wandb": {"project": "test-project", "tags": []}}
    result = baseline_experiment.run_experiment(cfg, workers=1)
    out = tmp_path / "data" / "work" / "feature_test"
    assert json.loads((out / "results.json").read_text()) == result
    assert result["rows"]["scoreable_validation"] == 1
    assert not set(result["groups"]["train"]) & set(result["groups"]["validation"])
    assert result["runs"] == {"seven_features": "test-run-1", "with_text_strokes": "test-run-2"}
    assert len(tracking_calls["runs"]) == len(tracking_calls["finished"]) == 2
    for i, (run_cfg, kwargs) in enumerate(tracking_calls["runs"]):
        assert kwargs == {"group": cfg["name"], "job_type": "baseline-ablation"}
        assert len(run_cfg["features"]["names"]) == 7 + i
        assert run_cfg["features"]["extra"] == (None if i == 0 else "text_stroke_sharpness")
        assert run_cfg["model"]["type"] == "gradient_boosting"
        assert run_cfg["model"]["params"]["random_state"] == cfg["seed"]
        assert run_cfg["split"]["strategy"] == "by_group"
        assert tracking_calls["checkpoints"][i][0].is_file()
        assert list(tracking_calls["tables"][i][1].columns) == ["family", "rmse"]
    assert tracking_calls["metrics"][1]["delta_val_rmse"] == result["page_bootstrap"]["diff"]
    F = pd.read_csv(out / "features.csv")
    compared = pd.read_csv(out / "validation_predictions.csv")
    for name, expected_width, score_key in [("seven_features", 7, "rmse_a"), ("with_text_strokes", 8, "rmse_b")]:
        saved = joblib.load(tmp_path / "models" / f"feature_test_{name}.joblib")
        assert len(saved["feature_names"]) == expected_width
        selected = F.set_index("image_id").loc[compared["image_id"], saved["feature_names"]]
        np.testing.assert_allclose(predict_baseline(saved["model"], selected), compared[name], rtol=0, atol=1e-12)
        ok = compared["eval_ok"] == 1
        assert result["page_bootstrap"][score_key] == pytest.approx(
            rmse(compared.loc[ok, "usability"], compared.loc[ok, name])
        )
        assert result["val_rmse"][name] == result["page_bootstrap"][score_key]
        assert tracking_calls["metrics"][0 if name == "seven_features" else 1]["final_val_rmse"] == result["val_rmse"][name]


@pytest.mark.parametrize("section,key,value", [("model", "type", "mlp"), ("split", "strategy", "random")])
def test_experiment_rejects_unsupported_model_and_split_choices(section, key, value):
    cfg = {"model": {"type": "gradient_boosting"}, "split": {"strategy": "by_group"}}
    cfg[section][key] = value
    with pytest.raises(ValueError, match=f"{section}.{key}"):
        baseline_experiment.run_experiment(cfg)

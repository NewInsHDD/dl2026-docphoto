"""Lab 3 homework 3: compare seven features with one added text-stroke feature.

    python -m src.baseline_experiment --config configs/lab3_baseline_text_strokes.yaml

Models, features and results are saved locally; no photographs are uploaded.
"""
from __future__ import annotations

import argparse
import json
from copy import deepcopy

import cv2
import joblib
import pandas as pd
import yaml

from src import config, evaluate, tracking
from src.data.dataset import build_cache, load_table
from src.data.splits import build_splits
from src.features import handcrafted
from src.models import baseline


def run_experiment(cfg: dict, workers: int = 4) -> dict:
    """Change only the feature columns, using identical rows and estimator settings."""
    if cfg["model"]["type"] != "gradient_boosting":
        raise ValueError("this baseline experiment supports model.type: gradient_boosting only")
    if cfg["split"]["strategy"] != "by_group":
        raise ValueError("this baseline experiment requires split.strategy: by_group")
    if cfg["features"]["extra"] != "text_stroke_sharpness":
        raise ValueError("this experiment compares text_stroke_sharpness with the original seven features")
    if cfg["data"]["feature_size"] != handcrafted.FEATURE_SIZE:
        raise ValueError("the text-stroke thresholds are defined for the 768 px cache")
    df = load_table(config.ROOT / cfg["data"]["labels"])
    df["path"] = [str(config.ROOT / cfg["data"]["images"] / f"{i}.jpg") for i in df["image_id"]]
    size = cfg["data"]["feature_size"]
    build_cache(df, size, workers)
    F = handcrafted.feature_table(df, size, workers, include_extra=True)
    split = cfg["split"]
    train_idx, val_idx = build_splits(df, split["group_column"], split["val_fraction"], split["seed"])
    val_df = df.iloc[val_idx]
    ok = val_df["eval_ok"].to_numpy() == 1
    if not ok.any():
        raise ValueError("validation has no scoreable photographs")
    y = df[config.TARGET].to_numpy()
    out = config.ROOT / "data" / "work" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    models_dir = config.ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    variants = {"seven_features": list(handcrafted.FEATURES), "with_text_strokes": list(F.columns)}
    predictions, slices, scores, run_configs, checkpoints = {}, {}, {}, {}, {}
    for name, columns in variants.items():
        model = baseline.fit_baseline(F.iloc[train_idx][columns], y[train_idx], seed=cfg["seed"])
        predictions[name] = baseline.predict_baseline(model, F.iloc[val_idx][columns])
        scores[name] = evaluate.rmse(y[val_idx][ok], predictions[name][ok])
        slices[name] = evaluate.by_slice(val_df[ok], predictions[name][ok], "family")["rmse"]
        run_cfg = deepcopy(cfg)
        run_cfg["name"] = f"{cfg['name']}_{name}"
        run_cfg["features"] = {"names": columns,
                               "extra": cfg["features"]["extra"] if name == "with_text_strokes" else None}
        run_cfg["model"]["params"] = model.get_params()
        run_configs[name] = run_cfg
        checkpoints[name] = models_dir / f"{run_cfg['name']}.joblib"
        joblib.dump({"model": model, "config": run_cfg, "feature_names": columns,
                     "train_index": train_idx, "val_index": val_idx},
                    checkpoints[name])

    bootstrap = evaluate.page_bootstrap(
        y[val_idx][ok], predictions["seven_features"][ok], predictions["with_text_strokes"][ok],
        val_df["page_id"].to_numpy()[ok], n=cfg["evaluation"]["bootstrap_samples"],
        seed=cfg["evaluation"]["bootstrap_seed"],
    )
    urls = {}
    for name, columns in variants.items():
        tracking.init_run(run_configs[name], group=cfg["name"], job_type="baseline-ablation")
        try:
            metrics = {"val_rmse": scores[name], "final_val_rmse": scores[name],
                       "n_features": len(columns), "train_rows": len(train_idx),
                       "validation_rows": len(val_idx), "scoreable_validation_rows": int(ok.sum())}
            if name == "with_text_strokes":
                metrics.update({"delta_val_rmse": bootstrap["diff"], "bootstrap_lo": bootstrap["lo"],
                                "bootstrap_hi": bootstrap["hi"],
                                "bootstrap_share_better": bootstrap["share_b_better"]})
            tracking.log_metrics(metrics)
            tracking.log_table("rmse_by_family", slices[name].rename("rmse").reset_index())
            tracking.log_checkpoint(checkpoints[name], run_configs[name]["name"],
                                    {"val_rmse": scores[name], "feature_names": columns})
            urls[name] = tracking.run_url()
        finally:
            tracking.finish()
    result = {"config": cfg, "rows": {"train": len(train_idx), "validation": len(val_idx),
                                     "scoreable_validation": int(ok.sum())},
              "groups": {"train": sorted(map(int, df.iloc[train_idx][split['group_column']].unique())),
                         "validation": sorted(map(int, val_df[split['group_column']].unique()))},
              "feature_names": list(F.columns), "val_rmse": scores, "runs": urls,
              "page_bootstrap": bootstrap}
    compared = val_df[["image_id", config.TARGET, "eval_ok", "page_id", "family"]].copy()
    for name, p in predictions.items():
        compared[name] = p
        compared[f"error_{name}"] = p - y[val_idx]
    compared.to_csv(out / "validation_predictions.csv", index=False)
    worst = compared[ok].copy()
    worst = worst.loc[worst["error_seven_features"].abs().sort_values(ascending=False).index]
    worst.head(10).to_csv(out / "worst_errors.csv", index=False)
    pd.DataFrame(slices).to_csv(out / "rmse_by_family.csv")
    F.assign(image_id=df["image_id"]).to_csv(out / "features.csv", index=False)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"results: {out}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the baseline with one extra handcrafted feature")
    parser.add_argument("--config", default="configs/lab3_baseline_text_strokes.yaml")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with open(args.config) as stream:
        cfg = yaml.safe_load(stream)
    cv2.setNumThreads(1)
    run_experiment(cfg, args.workers)


if __name__ == "__main__":
    main()

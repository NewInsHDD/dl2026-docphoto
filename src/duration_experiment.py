"""Lab 4 homework 2: longer training with safe augmentation and page bootstrap.

    python -m src.duration_experiment

Reuse the existing eight-epoch safe checkpoint and train fresh twelve- and
sixteen-epoch models. Save histories, comparisons and curves, and log to W&B.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src import config, evaluate, losses, tracking, train_cnn
from src.data.dataset import load_table
from src.data.inputs import load_inputs
from src.data.splits import build_splits
from src.models.build import build_model

GROUP = "lab4_homework_2"


def validate_configs(reference: dict, variants: list[dict]) -> None:
    """Keep learning settings fixed apart from duration and checkpoint logging."""
    if reference["train"]["epochs"] != 8 or reference["train"]["augment"] != "safe":
        raise ValueError("the reference must be an eight-epoch safe-augmentation checkpoint")
    if reference["data"] != {"kind": "grey", "pixel_size": 768}:
        raise ValueError("this comparison requires 768 px grey inputs")
    if [cfg["train"]["epochs"] for cfg in variants] != [12, 16]:
        raise ValueError("provide the twelve- and sixteen-epoch configs in that order")
    ignored = {"epochs", "log_checkpoint"}
    ref_train = {k: v for k, v in reference["train"].items() if k not in ignored}
    ref_split = {"strategy": "by_group", **reference["split"]}
    for cfg in variants:
        if cfg["seed"] != reference["seed"] or cfg["model"] != reference["model"]:
            raise ValueError("all runs must use the reference model and model seed")
        if cfg["data"] != reference["data"] or cfg["split"] != ref_split:
            raise ValueError("all runs must use the reference inputs and grouped split")
        if {k: v for k, v in cfg["train"].items() if k not in ignored} != ref_train:
            raise ValueError("only epochs and checkpoint logging may change between runs")
        if cfg["train"]["select"] != "last":
            raise ValueError("compare fixed last epochs, without selecting on validation")


def run_experiment(config_paths: list[Path], reference_path: Path, device: str | None = None) -> dict:
    """Train the assigned durations and compare their fixed last checkpoints."""
    configs = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in config_paths]
    reference = torch.load(reference_path, map_location="cpu", weights_only=False)
    validate_configs(reference["config"], configs)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    df = load_table()
    X = load_inputs(configs[0], df)
    split = configs[0]["split"]
    train_idx, val_idx = build_splits(df, split["group_column"], split["val_fraction"], split["seed"])
    y = df[config.TARGET].to_numpy()
    train_ok = df.iloc[train_idx]["eval_ok"].to_numpy() == 1
    ok = df.iloc[val_idx]["eval_ok"].to_numpy() == 1
    batches = train_cnn.make_batches(X, train_idx)
    np.testing.assert_allclose(
        [batches.scaler["mean"], batches.scaler["scale"]],
        [reference["scaler"]["mean"], reference["scaler"]["scale"]], rtol=0, atol=1e-10,
    )
    out = config.ROOT / "data" / "work" / "lab4_duration_comparison"
    out.mkdir(parents=True, exist_ok=True)
    loss = losses.from_state(reference["loss_state"])
    model = build_model(reference["config"], reference["in_shape"], loss)
    model.load_state_dict(reference["state_dict"])
    model.to(device)
    if device == "cuda":
        model.to(memory_format=torch.channels_last)
    predictions = {8: train_cnn.predict(model, batches, val_idx, loss, device)}
    reference_score = evaluate.rmse(y[val_idx][ok], predictions[8][ok])
    if abs(reference_score - reference["val_rmse"]) > 1e-4:
        raise ValueError("the reference checkpoint does not reproduce its recorded validation score")
    summary = [{"epochs": 8, "val_rmse": reference_score,
                "train_eval_rmse": evaluate.rmse(
                    y[train_idx][train_ok], train_cnn.predict(model, batches, train_idx, loss, device)[train_ok]
                )}]
    del model
    runs, histories, diagnostics = {}, {}, {}
    for cfg in configs:
        epochs = cfg["train"]["epochs"]
        result = train_cnn.train_model(cfg, X, df, train_idx, val_idx, device=device,
                                        group=GROUP, job_type="duration-training")
        history = result["history"]
        history.to_csv(out / f"history_{epochs}.csv", index=False)
        histories[epochs] = history
        predictions[epochs] = result["val_pred"]
        runs[epochs] = result["url"]
        (out / f"run_{epochs}.json").write_text(
            json.dumps({"config": cfg, "url": result["url"], "checkpoint": str(result["checkpoint"])}, indent=2) + "\n",
            encoding="utf-8",
        )
        summary.append({"epochs": epochs,
                        "val_rmse": evaluate.rmse(y[val_idx][ok], predictions[epochs][ok]),
                        "train_eval_rmse": evaluate.rmse(
                            y[train_idx][train_ok], train_cnn.predict(
                                result["model"], batches, train_idx, result["loss"], device
                            )[train_ok]
                        )})
        best = history.loc[history["val_rmse"].idxmin()]
        diagnostics[epochs] = {"minimum_val_epoch": int(best["epoch"]),
                               "minimum_val_rmse": float(best["val_rmse"]),
                               "last_val_minus_minimum": summary[-1]["val_rmse"] - float(best["val_rmse"]),
                               "online_train_rmse_at_minimum": float(best["train_rmse"]),
                               "online_train_rmse_at_last": float(history["train_rmse"].iloc[-1])}
    paired = []
    for a, b in [(8, 12), (8, 16), (12, 16)]:
        bootstrap = evaluate.page_bootstrap(y[val_idx][ok], predictions[a][ok], predictions[b][ok],
                                            df.iloc[val_idx]["page_id"].to_numpy()[ok])
        paired.append({"comparison": f"{b} minus {a}", **bootstrap})
    pd.DataFrame(summary).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "page_bootstrap.csv", index=False)
    compared = df.iloc[val_idx][["image_id", config.TARGET, "page_id", "eval_ok"]].copy()
    for epochs, values in predictions.items():
        compared[f"prediction_{epochs}"] = values
    compared.to_csv(out / "validation_predictions.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (epochs, history) in zip(axes, histories.items(), strict=True):
        ax.plot(history["epoch"], history["train_rmse"], ":o", label="training, augmented batches")
        ax.plot(history["epoch"], history["val_rmse"], "-o", label="validation")
        ax.axhline(reference_score, color="0.5", linestyle="--", label="8-epoch safe reference")
        ax.set(title=f"{epochs} epochs, safe augmentation", xlabel="epoch", ylabel="RMSE")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=160)
    report = {"runs": runs, "device": device, "rows": {"train": len(train_idx), "validation": len(val_idx),
                                                        "scoreable_validation": int(ok.sum())},
              "reference": {"checkpoint": str(reference_path), "config": reference["config"],
                            "sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest()},
              "scores": summary, "diagnostics": diagnostics, "page_bootstrap": paired}
    tracking.init_run({"name": "lab4_duration_comparison", "wandb": configs[0]["wandb"],
                       "configs": [str(p) for p in config_paths], "reference": report["reference"]},
                      group=GROUP, job_type="duration-comparison")
    try:
        tracking.log_table("duration_scores", pd.DataFrame(summary))
        tracking.log_table("paired_page_bootstrap", pd.DataFrame(paired))
        tracking.log_figure("learning_curves", fig)
        tracking.log_metrics({f"epochs_{r['epochs']}/val_rmse": r["val_rmse"] for r in summary})
        tracking.log_checkpoint(reference_path, "lab4_cnn_768_safe_8_reference",
                                {"val_rmse": reference_score, "epoch": 8})
        report["comparison_run"] = tracking.run_url()
    finally:
        tracking.finish()
        plt.close(fig)
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"results: {out}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 4: twelve and sixteen epochs with safe augmentation")
    parser.add_argument("--configs", nargs=2, type=Path,
                        default=[Path("configs/lab4_cnn_768_safe_12.yaml"), Path("configs/lab4_cnn_768_safe_16.yaml")])
    parser.add_argument("--reference-checkpoint", type=Path, default=Path("models/lab4_cnn_768_safe.pt"))
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    run_experiment(args.configs, args.reference_checkpoint, args.device)


if __name__ == "__main__":
    main()

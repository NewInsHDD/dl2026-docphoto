"""Turn a trained checkpoint into a Kaggle submission file.

    python -m src.predict --config configs/cnn.yaml \
                          --checkpoint models/cnn_best.pt \
                          --out submissions/cnn_best.csv

This file is a skeleton. The parts that define the *submission contract* are
written out, because getting them wrong wastes a submission. The parts that are
your model are marked TODO; for the lab 3 MLP they are: rebuild the model from
the checkpoint (it stores the config, the input size and the standardiser),
turn one image into pixels with `pixels_of_image`, standardise them with the
stored mean and scale, and run the model. This is homework, since the competition is not open
yet, and it is the first thing to test when it opens.

THE CONTRACT
------------
Output a CSV with exactly two columns and one row per test image:

    image_id,usability
    ph_00659482,0.8213
    ph_0112e28f,0.1044

* `image_id` is the test image filename **without its extension**, exactly as it
  appears in the competition's `sample_submission.csv`. Do not invent your own
  ids, do not reorder rows, and do not add an index column.
* `usability` is a float in [0, 1]. Clip it. A prediction of 1.3 is not a bolder
  guess, it is an error the metric will charge you for.
* Every id in `sample_submission.csv` must appear exactly once. A missing row is
  a rejected submission, not a zero.

THE RULE THAT SHAPES THIS FILE
------------------------------
Your prediction for an image must depend on **that image and your trained
weights only**. Not on other test images, not on any network call, not on an
OCR engine.

That is why the loop below runs one image at a time and why nothing is shared
between iterations. Batching for speed is fine, since a batch of independent
images still gives each its own answer. What is not fine is anything that pools
information across the test set. See section 2 of the project description.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src import losses
from src.data import inputs
from src.data.dataset import pixels_of_image
from src.data.inputs import as_cached
from src.models.build import build_model
from src.models.mlp import MLP


@dataclass
class Predictor:
    model: torch.nn.Module
    checkpoint: dict
    loss: losses.Loss | None = None

    @torch.inference_mode()
    def __call__(self, pixels: np.ndarray | torch.Tensor) -> float:
        if self.loss is None:
            x = torch.from_numpy(
                (pixels - self.checkpoint["scaler_mean"]) / self.checkpoint["scaler_scale"]
            ).unsqueeze(0)
            return float(self.model(x)[0])
        return float(self.loss.predict(self.model(pixels).float())[0])


def load_model(checkpoint: Path, cfg: dict):
    """Rebuild the architecture from the config and load the saved weights.

    Put the model in eval mode and disable gradients. Return something callable
    that maps one preprocessed image to one float.
    """
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    saved_cfg = saved["config"]
    kind = saved_cfg["model"]["type"]
    if kind not in ("mlp", "small_cnn", "resnet_small"):
        raise ValueError(f"unsupported model type {kind!r}")
    if (cfg["model"] != saved_cfg["model"]
            or cfg["data"]["pixel_size"] != saved_cfg["data"]["pixel_size"]
            or cfg["data"].get("kind", "grey") != saved_cfg["data"].get("kind", "grey")):
        raise ValueError("the model config, input kind and pixel_size must match the checkpoint")
    loss = None
    if kind == "mlp":
        if saved["in_dim"] != saved_cfg["data"]["pixel_size"] ** 2:
            raise ValueError("checkpoint input dimension does not match its pixel_size")
        scaler = {"mean": saved["scaler_mean"], "scale": saved["scaler_scale"]}
        model = MLP(saved["in_dim"], list(saved_cfg["model"]["hidden"]), saved_cfg["model"]["dropout"])
    else:
        size = saved_cfg["data"]["pixel_size"]
        if tuple(saved["in_shape"]) != (1, size, size):
            raise ValueError("checkpoint input shape does not match its grey pixel_size")
        scaler = saved["scaler"]
        loss = losses.from_state(saved["loss_state"])
        model = build_model(saved_cfg, tuple(saved["in_shape"]), loss)
    if scaler is not None:
        mean, scale = float(scaler["mean"]), float(scaler["scale"])
        if not np.isfinite(mean) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("checkpoint standardisation must have a finite mean and positive scale")
    model.load_state_dict(saved["state_dict"])
    model.eval()
    model.requires_grad_(False)
    return Predictor(model, saved, loss)


def preprocess(image_path: Path, cfg: dict, checkpoint: dict | None = None):
    """Read one image and turn it into model input.

    This must match training exactly. A resize or a normalisation that differs
    between training and prediction is the single most common reason a good
    validation score turns into a bad leaderboard score.
    """
    if cfg["model"]["type"] == "mlp":
        return pixels_of_image(as_cached(image_path), cfg["data"]["pixel_size"])
    if checkpoint is None:
        raise ValueError("CNN preprocessing requires the loaded checkpoint")
    return inputs.preprocess_one(image_path, cfg, checkpoint)


def predict_one(model, image_path: Path, cfg: dict) -> float:
    """One image in, one number out."""
    value = float(model(preprocess(image_path, cfg, getattr(model, "checkpoint", None))))
    if not np.isfinite(value):
        raise ValueError(f"non-finite prediction for {image_path}")
    return float(np.clip(value, 0.0, 1.0))


def main() -> None:
    ap = argparse.ArgumentParser(description="Write a Kaggle submission file")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True,
                    help="the weights that will produce this submission")
    ap.add_argument("--test-dir", default="data/raw/test",
                    help="directory of test images")
    ap.add_argument("--sample", default="data/raw/sample_submission.csv",
                    help="the competition's sample submission; defines ids and row order")
    ap.add_argument("--out", required=True, help="where to write the submission CSV")
    a = ap.parse_args()

    with open(a.config) as f:
        cfg = yaml.safe_load(f)

    # The sample submission is the source of truth for which ids exist and in
    # what order. Build the output from it rather than from a directory listing,
    # and the two can never disagree.
    sample = pd.read_csv(a.sample)
    if list(sample.columns) != ["image_id", "usability"]:
        raise SystemExit(f"unexpected sample columns: {list(sample.columns)}")

    model = load_model(Path(a.checkpoint), cfg)
    test_dir = Path(a.test_dir)

    predictions = []
    for image_id in sample["image_id"]:
        image_path = test_dir / f"{image_id}.jpg"
        if not image_path.exists():
            raise SystemExit(f"missing test image: {image_path}")
        predictions.append(predict_one(model, image_path, cfg))

    out = pd.DataFrame({"image_id": sample["image_id"], "usability": predictions})
    out["usability"] = out["usability"].clip(0.0, 1.0)

    # Checks worth running before every upload. Each of these has cost somebody
    # a submission slot at some point.
    assert len(out) == len(sample), "row count does not match the sample submission"
    assert out["image_id"].is_unique, "duplicate image_id"
    assert out["usability"].notna().all(), "NaN in predictions"
    assert out["usability"].between(0, 1).all(), "prediction outside [0, 1]"

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"wrote {len(out)} rows to {a.out}")
    print(out["usability"].describe())
    print("\nRemember: the checkpoint that produced this file is part of your "
          "submission. Keep it, and record which run it came from.")


if __name__ == "__main__":
    main()

"""Train the MLP on raw pixels and log the run to Weights & Biases.

    python -m src.train --config configs/lab3_mlp.yaml

Given: pixel standardisation, the epoch loop with its logging, and the
checkpoint. Yours, each a few lines, each with its contract in the docstring:

    make_optimizer   TASK 3
    train_epoch      TASK 4   the minibatch loop
    predict          TASK 5   model outputs as numpy
    validate         TASK 6   RMSE on the scoreable validation rows

Read the given parts once. There is no framework underneath: this file is the
whole of supervised training.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import yaml

from src import config, tracking
from src.data.dataset import load_table, pixel_table
from src.data.splits import build_splits
from src.evaluate import rmse  # noqa: F401  (TASK 6 needs it)
from src.models.mlp import MLP
from src.seed import set_seed


class Standardiser:
    """Zero mean and unit variance over all pixels, fitted on the training rows only.

    One mean and one scale for the whole image, not one per pixel: with a
    thousand training rows a per-pixel estimate is mostly noise. Fitting on
    all rows would leak the validation distribution into training; a small
    leak, but the habit matters. The two numbers go into the checkpoint so
    that prediction uses exactly the same transform.
    """

    def fit(self, X: np.ndarray) -> Standardiser:
        self.mean = float(X.mean())
        self.scale = float(X.std()) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.scale


def to_tensor(a, device: str) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)


# --------------------------------------------------------------- your part

def make_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """TASK 3. The optimiser, using cfg['train']['lr'] and cfg['train']['weight_decay']."""
    # AdamW: weight decay decoupled from the adaptive step, so it really is L2
    # shrinkage rather than being rescaled away per parameter as in Adam.
    tr = cfg["train"]
    return torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])


def train_epoch(model: torch.nn.Module, optimizer: torch.optim.Optimizer, loss_fn: torch.nn.Module,
                X: torch.Tensor, y: torch.Tensor, batch_size: int, generator: torch.Generator) -> float:
    """TASK 4. One pass over the training rows in shuffled minibatches.

    Draw the order with `torch.randperm(len(X), generator=generator)` so the
    run is reproducible, step the optimiser once per minibatch, and return the
    mean training loss over the epoch, weighted by minibatch size.
    """
    model.train()                                      # dropout on; predict() switches it off
    order = torch.randperm(len(X), generator=generator).to(X.device)
    total = 0.0
    for start in range(0, len(X), batch_size):
        idx = order[start:start + batch_size]
        optimizer.zero_grad()
        loss = loss_fn(model(X[idx]), y[idx])
        loss.backward()
        optimizer.step()
        total += loss.item() * len(idx)                # the last batch may be smaller
    return total / len(X)


def predict(model: torch.nn.Module, X: torch.Tensor, batch_size: int = 1024) -> np.ndarray:
    """TASK 5. The model's outputs for every row of X, as a numpy array of shape (len(X),).

    Evaluation mode, no gradients, and it must give the same answer for a row
    whether that row is predicted alone or inside a batch.
    """
    was_training = model.training
    model.eval()                                       # dropout off: deterministic, batch-independent
    with torch.no_grad():
        out = torch.cat([model(X[i:i + batch_size]) for i in range(0, len(X), batch_size)])
    model.train(was_training)
    return out.cpu().numpy()


def validate(model: torch.nn.Module, X_val: torch.Tensor, y_val: np.ndarray, ok: np.ndarray) -> float:
    """TASK 6. RMSE on the validation rows where `ok` is True (the scoreable ones)."""
    return rmse(np.asarray(y_val)[ok], predict(model, X_val)[ok])


# ------------------------------------------------------------------ given

def train_mlp(cfg: dict, X: np.ndarray, df: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray,
              device: str | None = None, tags: list[str] | None = None, log=print) -> dict:
    """Train on the pixel rows train_idx, validate on val_idx after every epoch, log everything.

    `X` is the pixel table, one row per row of `df`. Returns the history, the
    validation predictions after the first and the last epoch, the trained
    model, the checkpoint path and the W&B run page.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"])
    tr = cfg["train"]
    early = tr.get("early_stopping")
    if tr["epochs"] < 1:
        raise ValueError("epochs must be positive")
    train_idx = np.asarray(train_idx, dtype=int)
    val_idx = np.asarray(val_idx, dtype=int)
    fit_idx, monitor_idx = train_idx, val_idx
    stop_idx = np.array([], dtype=int)
    if early is not None:
        if early["patience"] < 1 or early.get("min_delta", 0.0) < 0:
            raise ValueError("early-stopping patience must be positive and min_delta non-negative")
        if not 0 < early["val_fraction"] < 1:
            raise ValueError("early-stopping val_fraction must lie between 0 and 1")
        group_column = cfg["split"]["group_column"]
        if set(df.iloc[train_idx][group_column]) & set(df.iloc[val_idx][group_column]):
            raise ValueError("training and outer validation must hold disjoint groups")
        fit_pos, stop_pos = build_splits(df.iloc[train_idx], group_column,
                                         early["val_fraction"], early["seed"])
        fit_idx, stop_idx = train_idx[fit_pos], train_idx[stop_pos]
        if not len(fit_idx) or not len(stop_idx):
            raise ValueError("early stopping needs separate non-empty fitting and stopping groups")
        monitor_idx = stop_idx
    y_all = df[config.TARGET].to_numpy()
    scoreable = df["eval_ok"].to_numpy() == 1
    monitor_ok = scoreable[monitor_idx]
    if not monitor_ok.any():
        raise ValueError("the monitoring split has no scoreable photographs")

    scaler = Standardiser().fit(X[fit_idx])
    X_tr = to_tensor(scaler.transform(X[fit_idx]), device)
    X_monitor = to_tensor(scaler.transform(X[monitor_idx]), device)
    y_tr = to_tensor(y_all[fit_idx], device)
    y_monitor = y_all[monitor_idx]
    ok = scoreable[val_idx]
    train_ok = scoreable[fit_idx] if early is not None else np.ones(len(fit_idx), dtype=bool)
    if not ok.any() or not train_ok.any():
        raise ValueError("fitting and validation splits must have scoreable photographs")

    model = MLP(in_dim=X.shape[1], hidden=list(cfg["model"]["hidden"]), dropout=cfg["model"]["dropout"],
                prior=float(y_tr.mean())).to(device)
    optimizer = make_optimizer(model, cfg)
    loss_fn = torch.nn.MSELoss()           # the metric is RMSE; same minimiser
    generator = torch.Generator().manual_seed(cfg["seed"])

    tracking.init_run(cfg, tags=tags)
    history, snapshots = [], {}
    metric_name = "val_rmse" if early is None else "stop_rmse"
    best_score, best_epoch, best_state, waiting = float("inf"), None, None, 0
    log(f"{cfg['name']}: {len(fit_idx)} train / {len(stop_idx)} stopping / {len(val_idx)} val rows, {X.shape[1]} inputs, "
        f"{sum(p.numel() for p in model.parameters()):,} parameters, {device}")
    if early is not None:
        log(f"fitting groups {sorted(df.iloc[fit_idx][group_column].unique())}, "
            f"stopping groups {sorted(df.iloc[stop_idx][group_column].unique())}, "
            f"untouched validation groups {sorted(df.iloc[val_idx][group_column].unique())}")
    for epoch in range(1, tr["epochs"] + 1):
        t0 = time.time()
        loss = train_epoch(model, optimizer, loss_fn, X_tr, y_tr, tr["batch_size"], generator)
        val = validate(model, X_monitor, y_monitor, monitor_ok)
        train_eval = rmse(y_tr.cpu().numpy()[train_ok], predict(model, X_tr)[train_ok])   # dropout off, as in validation
        row = {"epoch": epoch, "train_loss": loss, "train_rmse": train_eval, metric_name: val,
               "seconds": time.time() - t0}
        history.append(row)
        tracking.log_metrics({"train_loss": loss, "train_rmse": train_eval, metric_name: val}, step=epoch)
        if epoch in (1, tr["epochs"]) or epoch % tr.get("log_every", 10) == 0:
            log(f"epoch {epoch:3d}  train loss {loss:.4f}  train RMSE {train_eval:.4f}  {metric_name} {val:.4f}")
        if early is None:
            if epoch in (1, tr["epochs"]):
                snapshots[epoch] = predict(model, X_monitor)
        else:
            if not np.isfinite(val):
                tracking.finish()
                raise ValueError("early-stopping RMSE is not finite")
            if val < best_score - early.get("min_delta", 0.0):
                best_score, best_epoch, waiting = val, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                waiting += 1
            if waiting >= early["patience"]:
                log(f"early stopping after epoch {epoch}; restoring epoch {best_epoch}")
                break

    selected_epoch = epoch if early is None else best_epoch
    if early is None:
        val_pred, final_val = snapshots[epoch], history[-1]["val_rmse"]
    else:
        model.load_state_dict(best_state)
        X_va = to_tensor(scaler.transform(X[val_idx]), device)
        val_pred = predict(model, X_va)
        final_val = rmse(y_all[val_idx][ok], val_pred[ok])
        snapshots[selected_epoch] = val_pred
        log(f"selected epoch {selected_epoch}, stopping RMSE {best_score:.4f}; "
            f"untouched validation RMSE {final_val:.4f}")

    ckpt = config.ROOT / "models" / f"{cfg['name']}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg, "in_dim": X.shape[1],
                "scaler_mean": scaler.mean, "scaler_scale": scaler.scale,
                "epoch": selected_epoch, "epochs_ran": epoch, "val_rmse": final_val,
                "train_index": fit_idx, "stop_index": stop_idx, "val_index": val_idx}, ckpt)
    tracking.log_checkpoint(ckpt, cfg["name"], {"val_rmse": final_val, "epoch": selected_epoch})
    summary = {"final_val_rmse": final_val, "selected_epoch": selected_epoch, "epochs_ran": epoch}
    if early is not None:
        summary["best_stop_rmse"] = best_score
    tracking.log_metrics(summary)
    url = tracking.run_url()
    tracking.finish()
    return {"history": pd.DataFrame(history), "val_pred": val_pred, "snapshots": snapshots,
            "model": model, "checkpoint": ckpt, "url": url, "val_index": val_idx, "ok": ok,
            "val_rmse": final_val, "best_epoch": selected_epoch, "epochs_ran": epoch,
            "train_index": fit_idx, "stop_index": stop_idx}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the MLP from a config")
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    df = load_table()
    X = pixel_table(df, cfg["data"]["pixel_size"])
    train_idx, val_idx = build_splits(df, cfg["split"]["group_column"], cfg["split"]["val_fraction"], cfg["split"]["seed"])
    result = train_mlp(cfg, X, df, train_idx, val_idx)
    print(f"final val RMSE {result['val_rmse']:.4f}  checkpoint {result['checkpoint']}  "
          f"run {result['url']}")


if __name__ == "__main__":
    main()

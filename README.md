# Lab 3 — a baseline and a first network

This folder is the project template with the plumbing filled in: a data
loader, a resize cache, a pixel table, seven handcrafted features, a
gradient-boosting baseline, Weights & Biases logging and the skeleton of a
training script. Six places are left for you, marked `TASK` in the source:
the grouped split, an MLP on raw pixels, the optimiser, the minibatch loop,
prediction and validation. The notebook `notebooks/lab3_baseline.ipynb` walks
through them in 90 minutes.

By the end of the lab this folder is your project repository, public on
GitHub, with the lab solved and committed. The project description has the
rules; the rest of this README has the infrastructure.

## Lab 3 homework 1 — honest early stopping

`train_mlp` supports early stopping through `train.early_stopping`. The original
`configs/lab3_mlp.yaml` still runs all 60 epochs, as in the lab. The homework
uses [configs/lab3_mlp_early_stopping.yaml](configs/lab3_mlp_early_stopping.yaml):
the same 64 px MLP, model seed 42, and outer split seed 3, with an additional
grouped stopping split inside the training data.

The three subsets have separate jobs: fitting rows update the weights,
stopping rows choose which epoch's weights to keep, and outer validation rows
measure the selected model once. Choosing the epoch with the lowest outer
validation error would use that set to make a training decision and could
make its reported score optimistic. The inner stopping split leaves the
outer set independent of that decision.

| run | fitting photographs | validation RMSE |
|---|---:|---:|
| Lab 3 MLP, epoch 60 (saved notebook result) | 1461 | 0.2587 |
| Honest early stopping, selected epoch 2 | 898 | **0.2308** |

Measured on 12 November 2026, using CUDA. The outer validation set remains
strict unit **4**, with **380 photographs**. Of the original 1461 training
photographs, the inner split reserves strict units **5 and 8** (**563 photos**)
for stopping and fits on units **1, 3 and 6** (**898 photos**). Whole groups are
held out until at least 20% of the training rows are reserved; the resulting
fraction can therefore exceed 20%. Its seed is 3, independent of the model seed.

The standardiser and the model's initial prior use only the fitting rows.
Stopping RMSE excludes `eval_ok = 0`, as does final validation. With patience
10, minimum improvement 0 and a maximum of 60 epochs, the best stopping RMSE
was **0.2081 at epoch 2**. Training stopped at epoch 12, restored a copy of the
epoch-2 weights, and only then predicted and scored the outer validation set.
The saved checkpoint is `models/lab3_mlp_early_stopping.pt`; the original
`models/lab3_mlp.pt` is retained.

The homework score is better than the original last epoch, but still worse
than the seven-feature baseline (0.1732). This comparison also changes the
number of fitting examples, so it does not isolate the effect of stopping alone.
The outer score was not used to tune the stopping split or patience.

To reproduce the homework run with W&B logging:

```bash
docker compose run --rm -e WANDB_MODE=online dev python -m src.train --config configs/lab3_mlp_early_stopping.yaml
```

The metrics, config and selected checkpoint are uploaded in the
[W&B run](https://wandb.ai/zuazc7-budapesti-m-szaki-s-gazdas-gtudom-nyi-egyetem/dl2026-docphoto/runs/wdd7u4h7).
The checkpoint is model artifact `lab3_mlp_early_stopping:v0`. Per-epoch
history contains `stop_rmse`; `final_val_rmse` is logged only after selection.
The function returns that final score as
`result["val_rmse"]`, together with `best_epoch`, `epochs_ran` and the indices
of the fitting, stopping and outer validation rows. Configs without early
stopping retain the lab notebook's per-epoch `val_rmse` history and snapshots.

## Lab 3 homework 2 — MLP prediction command

`src/predict.py` rebuilds the MLP from its checkpoint and applies the saved
standardisation in evaluation mode, without gradients. The supplied model
configuration and pixel size must match the checkpoint. For each original
photograph, preprocessing recreates the 768 px JPEG cache in memory before
reducing it to the MLP's input size. This matches training without needing
cached training photographs or their labels at prediction time.

Checked on 20 training photographs selected with random seed 42, against
`src.train.predict` on the cached training pixel table. The preprocessed pixels
match exactly. The maximum absolute prediction differences were **1.2e-7**
for `models/lab3_mlp.pt` and **6.0e-8** for
`models/lab3_mlp_early_stopping.pt`, within float32 batching precision.

The dry-run output is `submissions/lab3_mlp_check20.csv`, with exactly the
sample's 20 IDs in the same order, columns `image_id,usability`, and finite
scores in [0, 1]. The sample and generated predictions stay out of git.

Create the same sample of training IDs with placeholder scores:

```powershell
docker compose run --rm dev python -c "import pandas as pd; pd.read_csv('data/raw/train.csv').sample(20, random_state=42)[['image_id']].assign(usability=0.0).to_csv('data/work/lab3_mlp_sample20.csv', index=False)"
```

Then generate the predictions:

```powershell
docker compose run --rm dev python -m src.predict `
    --config configs/lab3_mlp_early_stopping.yaml `
    --checkpoint models/lab3_mlp_early_stopping.pt `
    --test-dir data/raw/train `
    --sample data/work/lab3_mlp_sample20.csv `
    --out submissions/lab3_mlp_check20.csv
```

## Lab 3 homework 3 — one additional handcrafted feature

The original baseline's worst errors were inspected on the 2048 px originals.
Some readable, mostly blank table pages were scored much too low, while
blurred table text was scored too high. Whole-frame sharpness is diluted by
empty paper and can be inflated by background edges and table rules; the
minimum-sharpness tile can also land on an empty part of the page.

The new feature, `text_stroke_sharpness`, measures sharpness around short dark
strokes at the same 768 px resolution as the original seven features:

1. A 15 x 15 black-hat filter measures dark detail relative to its local
   background. Pixels with contrast of at least 16 grey levels are candidates.
2. Horizontal and vertical morphological openings of length 31 remove long
   table rules and page borders from those candidates.
3. The feature is the mean squared Laplacian on the remaining pixels, or zero
   if none remain. Blank margins do not dilute this average. This uses image
   operations only, without OCR or metadata.

The eight-feature version is opt-in:
`handcrafted.feature_table(df, include_extra=True)`. Existing calls retain
the original seven features, so the lab notebook baselines remain reproducible.

Both models used the same 1461 training photographs, seed 42 and the unchanged
`HistGradientBoostingRegressor` settings. The split seed was 3, holding out
strict unit 4; RMSE used the same 380 scoreable validation photographs.

`src/baseline_experiment.py` explicitly fits and scores two variants:
`seven_features` selects the original `handcrafted.FEATURES` columns, while
`with_text_strokes` selects those seven plus the added column. Each calls
`fit_baseline` from `src/models/baseline.py`, predicts the validation rows and
calls `evaluate.rmse` on rows with `eval_ok = 1`. The original baseline is
retrained in this comparison, using the same implementation and settings as
the lab notebook; its score is computed from predictions. The shared comparison
config declares `model.type: gradient_boosting` and `split.strategy: by_group`,
and the runner rejects unsupported values.

| validation rows | original seven features | seven + text-stroke sharpness |
|---|---:|---:|
| All | 0.1732 | **0.1556** |
| Table | 0.2055 | 0.1832 |
| Receipt | 0.1125 | 0.1045 |

The overall difference is **-0.0177 RMSE** (about 10.2% lower). A paired
bootstrap with 2000 resamples of the 10 validation pages gives a 95% interval
of **[-0.0348, -0.0003]** for the RMSE difference; the added feature wins in
97.7% of those resamples. This is an exploratory development-set result:
the feature was motivated by errors on this same validation set. The bootstrap
measures variation across pages and does not account for feature-design choices.

Reproduce the comparison:

```powershell
docker compose run --rm -e WANDB_MODE=online dev python -m src.baseline_experiment --config configs/lab3_baseline_text_strokes.yaml
```

Each variant creates a separate W&B run in the group
`lab3_baseline_text_strokes`, with its actual feature names, estimator
parameters, validation RMSE, per-family RMSE and model artifact. The extended
run also records the RMSE difference and paired bootstrap results.

Recorded runs: [original seven features](https://wandb.ai/zuazc7-budapesti-m-szaki-s-gazdas-gtudom-nyi-egyetem/dl2026-docphoto/runs/bg1h49q9)
and [with text-stroke sharpness](https://wandb.ai/zuazc7-budapesti-m-szaki-s-gazdas-gtudom-nyi-egyetem/dl2026-docphoto/runs/u0mo89vi).
Both uploads were verified, including their model artifacts.

The command saves `results.json`, `rmse_by_family.csv`, `worst_errors.csv`,
`validation_predictions.csv` and `features.csv` under
`data/work/lab3_baseline_text_strokes/`. The model files are
`models/lab3_baseline_text_strokes_seven_features.joblib` and
`models/lab3_baseline_text_strokes_with_text_strokes.joblib`. Each stores the
estimator, ordered feature names, config and split indices. Generated files
stay out of git.

## Lab 4 homework 1 — CNN checkpoint prediction

The prediction command now supports the lab-4 CNN checkpoint as well as the
lab-3 MLP. The CSV contract and image-by-image prediction loop are shared;
checkpoint reconstruction and input preparation depend on the model:

| | Lab 3 MLP | Lab 4 CNN |
|---|---|---|
| Input | Flattened grey pixels | Batch of one `(1, 1, H, W)` image |
| Standardisation | `scaler_mean`, `scaler_scale` | `scaler["mean"]`, `scaler["scale"]` |
| Model reconstruction | `MLP` with saved `in_dim` | `build_model` with saved `in_shape` and loss |
| Output | Model already returns a probability | Model returns a logit; `loss.predict` converts it once |

For CNNs, `src/predict.py` restores the loss with `losses.from_state`, rebuilds
the architecture from the checkpoint config, loads weights and uses
`inputs.preprocess_one` before inference in evaluation mode without gradients.
The supplied config must match the checkpoint's model, pixel size and input
kind. Prediction uses the input photograph and checkpoint only and makes no
network calls.

The supplied `inputs.preprocess_one` needed one correction: CNN training
stores images as uint8, which rounds the 0.5 padding to 128/255 when converted
back to floats. Prediction now reproduces that byte round-trip before applying
the saved standardisation. The MLP keeps its original float-pixel preprocessing.

Dry run on all **380 validation photographs** from strict unit 4, using the
existing epoch-8 `models/lab4_cnn_768.pt`, produced RMSE **0.1741**, matching the
notebook to four decimals. The CPU CSV score is 0.1740576832; the checkpoint's
saved CUDA score is 0.1740609348. The small numerical difference does not
change the reported four-decimal score.

On CPU, all 380 image-by-image predictions match `train_cnn.predict` on the
cached training inputs within **1.2e-7**. The verification report, including
the checkpoint SHA-256, is `data/work/lab4_cnn_prediction_check.json`. The
[W&B verification run](https://wandb.ai/zuazc7-budapesti-m-szaki-s-gazdas-gtudom-nyi-egyetem/dl2026-docphoto/runs/a1akdxi0)
records the metrics and the existing epoch-8 checkpoint as model artifact
`lab4_cnn_768_prediction_check:v0`. This logging was done after the local
prediction check, separately from the network-free prediction command.

Run the homework command:

```powershell
docker compose run --rm dev python -m src.predict `
    --config configs/lab4_cnn_768.yaml `
    --checkpoint models/lab4_cnn_768.pt `
    --test-dir data/raw/train `
    --sample data/work/val_sample.csv `
    --out submissions/val_dryrun.csv
```

`data/work/val_sample.csv` is the validation sample written by the lab-4
notebook's final analysis cell. The output preserves its IDs and order and
contains finite scores in [0, 1].

## Lab 4 homework 2 — longer training with safe augmentation

Trained fresh 12- and 16-epoch models at 768 px with safe augmentation, using
the same model, seed 42, split seed 3 and learning settings as the existing
8-epoch safe-augmentation checkpoint. The configs are
[lab4_cnn_768_safe_12.yaml](configs/lab4_cnn_768_safe_12.yaml) and
[lab4_cnn_768_safe_16.yaml](configs/lab4_cnn_768_safe_16.yaml). Both select the
fixed **last epoch** and upload that checkpoint to W&B.

The reference is `models/lab4_cnn_768_safe.pt`, reused without retraining. It
uses safe augmentation, unlike the unaugmented 8-epoch model in homework 1.
All three scores use the same 380 photographs of strict unit 4; all fitting
uses the other 1461 rows. Training evaluation below excludes `eval_ok = 0`
and uses unaugmented inputs in evaluation mode.

| duration | clean training RMSE | validation RMSE |
|---|---:|---:|
| 8 epochs, existing safe reference | 0.1821 | 0.1804 |
| 12 epochs | 0.1758 | 0.1693 |
| 16 epochs | 0.1670 | **0.1674** |

**Overfitting:** there is no convincing sustained divergence by epoch 16.
The 12-epoch run reaches its lowest validation RMSE of 0.1671 at epoch 9,
then fluctuates and ends at 0.1693. The 16-epoch run reaches 0.1666 at epoch
14, then ends only 0.0008 higher at 0.1674 while training RMSE continues to
fall overall. These are weak late reversals or a plateau, not a reliable
onset of substantial overfitting. The minima are diagnostic observations;
the reported models remain the preassigned epochs 12 and 16.

The saved curves plot the trainer's online RMSE on augmented minibatches
against unaugmented validation RMSE, so their levels are not directly
comparable. The clean training values in the table above are separate final
evaluation passes. Each run starts from the same seeded initialization, but
the warmup/cosine schedule stretches with its total duration; the 12- and
16-epoch runs are not continuations or shared prefixes of the 8-epoch run.

Paired page bootstrap: 2000 resamples, seed 0, over the same 10 validation
pages. Differences are longer minus shorter, so negative favours the longer
run.

| comparison | RMSE difference | 95% page-bootstrap interval | longer wins in resamples |
|---|---:|---|---:|
| 12 minus 8 | -0.0111 | [-0.0222, -0.0011] | 98.9% |
| 16 minus 8 | -0.0130 | [-0.0254, -0.0010] | 98.2% |
| 16 minus 12 | -0.0018 | [-0.0135, +0.0081] | 62.8% |

Both longer runs improve on the 8-epoch safe reference on this split. The
16-versus-12 interval includes zero, so this experiment does not establish
that the extra four epochs improve generalisation. The intervals describe
page sampling for this split and seed, not variability across training seeds.

W&B runs: [12 epochs](https://wandb.ai/zuazc7-budapesti-m-szaki-s-gazdas-gtudom-nyi-egyetem/dl2026-docphoto/runs/ad1rj4xx),
[16 epochs](https://wandb.ai/zuazc7-budapesti-m-szaki-s-gazdas-gtudom-nyi-egyetem/dl2026-docphoto/runs/1o4e7k1l),
and [comparison, curves and bootstrap tables](https://wandb.ai/zuazc7-budapesti-m-szaki-s-gazdas-gtudom-nyi-egyetem/dl2026-docphoto/runs/eptnl3wc).
All are in group `lab4_homework_2`. Both training histories and model artifacts
were verified online; the comparison run also stores the reference checkpoint.

Reproduce the complete experiment:

```powershell
docker compose run --rm -e WANDB_MODE=online dev python -m src.duration_experiment
```

The runner checks that the learning settings match the reference, trains both
durations, and saves histories, scores, paired bootstrap results, validation
predictions and `learning_curves.png` under
`data/work/lab4_duration_comparison/`. The new checkpoints are
`models/lab4_cnn_768_safe_12.pt` and `models/lab4_cnn_768_safe_16.pt`.

## Before the lab

Do these at home. In class they cost the hour.

**1. Docker and the environment.**

```bash
cp .env.example .env          # Windows PowerShell: Copy-Item .env.example .env
docker compose build
docker compose run --rm dev python scripts/check_env.py
```

If your machine has an NVIDIA GPU, uncomment the `COMPOSE_FILE` line for your
operating system in `.env`. Today's lab runs fine on a CPU.

**2. Weights & Biases.** Sign up or log in at https://wandb.ai, then copy your
API key from **https://wandb.ai/authorize** and paste it into `.env` after
`WANDB_API_KEY=`. Without a key your runs go to an anonymous account; that
works for today, not for the semester. Never commit `.env`.

**3. The training data.** It is a private Kaggle dataset, about 800 MB. The
link is on the lab slides and on Moodle. **Do not share the link and do not
re-upload the photographs anywhere**: they are your classmates' photographs and
for this course only.

Log in to Kaggle with the one account you will use for the whole semester,
open the link, press **Download**, and unpack the ZIP into this repository so
that `data/raw/train.csv` and `data/raw/train/` (1841 `.jpg` files) exist:

```bash
unzip ~/Downloads/archive.zip -d data/raw                                    # Linux, macOS
```

```powershell
Expand-Archive "$HOME\Downloads\archive.zip" -DestinationPath data\raw      # Windows PowerShell
```

The ZIP may be saved under another name; use whatever your browser saved.

**4. The caches and the tests.**

```bash
docker compose run --rm dev python -m src.data.dataset      # must report 1841 images; a few minutes
docker compose run --rm dev pytest                          # the two split tests fail: they are TASK 1
```

The dataset command prepares the 768 px JPEG cache and the 64 px pixel table
under `data/work/`. Existing cached images are skipped and a matching pixel
table is reused. Run it for initial setup or to rebuild missing caches; it
does not need to run before every experiment. Keep `src/data/dataset.py`:
training and the notebooks import its data-loading and preprocessing functions.

If the first command reports a number other than 1841, or cannot find
`train.csv`, the files are one folder too deep or too shallow:
`data/raw/train.csv` has to exist exactly there.

## Running the notebook from Docker

Nothing runs on your host except Docker. Jupyter runs inside the container
and you open it in a browser.

1. From the repository root, start Jupyter Lab:

   ```bash
   docker compose up lab
   ```

2. Wait for the line `Jupyter Server ... is running at` and open
   **http://localhost:8888** in your browser. There is no password or token.
3. In the file browser on the left, open `notebooks/lab3_baseline.ipynb`.
4. Edit the `src/` files in your own editor on the host. The project folder
   is mounted into the container, so the notebook sees every saved change;
   rerun the cell, and its `importlib.reload` picks the change up.
5. To stop, press `Ctrl+C` in the terminal, then run `docker compose down`.

**From VS Code instead of the browser.** Start the container as in step 1,
open the notebook in VS Code, click **Select Kernel → Existing Jupyter
Server**, and enter `http://localhost:8888`.

**If something goes wrong.**

| symptom | fix |
|---|---|
| `port is already allocated` | another Jupyter is running: `docker compose down`, or stop the other one |
| the notebook does not see your W&B key | you edited `.env` after starting: `docker compose down`, then `docker compose up lab` |
| `ModuleNotFoundError: src` | the notebook was opened from outside the container; use the browser at localhost:8888 |
| a cell keeps running old code | save the file, then rerun the cell; if it persists, *Kernel → Restart* |

Git runs on your host, not in the container: commit and push from a host
terminal in this folder.

---

## Everyday commands

```bash
docker compose run --rm dev bash                    # interactive shell
docker compose run --rm dev pytest                  # tests
docker compose run --rm dev ruff check .            # lint
docker compose run --rm dev python -m src.train --config configs/cnn.yaml
docker compose up lab                               # Jupyter Lab, localhost:8888
```

There is deliberately no Makefile. The commands above *are* the interface, and
when something breaks you will be debugging Docker rather than a wrapper around
it.

## How the container is put together

Three details, because they are the ones that break when you change something.

**The project is mounted, not copied.** Editing a file on your host changes it
in the container immediately. You only need `docker compose build` again when
`requirements.txt` or the `Dockerfile` changes.

**Torch comes from the base image and is deliberately not in
`requirements.txt`.** Installing it again would fetch a second, possibly
CPU-only build and quietly waste your GPU.

**The container runs as a normal user, not root**, so the files it writes into
your project are yours. If your host user id is not 1000 you will see permission
errors; rebuild with `docker compose build --build-arg UID=$(id -u)`.

---

## Layout

```
src/
  config.py            project root, target column, seed
  data/
    dataset.py         the table, the 768 px cache, the pixel table
    splits.py          the grouped split (TASK 1)
  features/
    handcrafted.py     classical image quality features
  models/
    baseline.py        features + a classical regressor
    mlp.py             the first network (TASK 2)
    cnn.py             convolutional models, a stub for later
  seed.py              reproducibility
  tracking.py          Weights & Biases
  train.py             the training script (TASKS 3-6 inside)
  evaluate.py          scoring and error breakdown
  predict.py           writes a submission file  <- read the contract in it

configs/               one YAML per experiment; lab3_mlp.yaml is the in-class run
scripts/check_env.py   verifies the container, prints versions and GPU status
notebooks/             exploration; move anything reusable into src/
tests/                 start with test_splits.py
data/raw/              what you were given, read only
data/work/             everything derived from it, regenerable
models/                checkpoints
submissions/           competition files
```

Nothing under `data/`, `models/` or `submissions/` is tracked by git.

## Making a Kaggle submission

One command produces one file:

```bash
docker compose run --rm dev python -m src.predict \
    --config configs/cnn.yaml \
    --checkpoint models/cnn_best.pt \
    --out submissions/cnn_best.csv
```

Then upload `submissions/cnn_best.csv` to the competition page.

The file has exactly two columns, `image_id` and `usability`, one row per test
image in the order of the competition's `sample_submission.csv`, every value a
float in [0, 1]. `src/predict.py` builds the output *from the sample
submission* rather than from a directory listing, so the ids and the row order
cannot drift, and it asserts the row count, uniqueness, no NaNs and the value
range before writing. Each of those has cost somebody a submission slot.

**One image in, one prediction out.** Your prediction for an image depends on
that image and your trained weights only, which is why the loop in `predict.py`
handles one image at a time and shares nothing between iterations. Batching for
speed is fine. Pooling anything across the test set is not; section 2 of the
project description says why.

**The checkpoint is part of the submission.** You hand in the weights that
produced your predictions, not a later or better version. Log every checkpoint
to W&B as an artifact of the run that made it and this question answers itself.

## The order of work

1. **Write the split.** Before any model. See below.
2. **Look at the data.** Plot the label distribution. Compare the best and
   worst photos *at full resolution*: a thumbnail hides the difference between
   a dark page and a blurred one.
3. **Train a network.** Pretrained backbone, regression head. Get one run
   working end to end, with a checkpoint and a submission file, before you
   improve anything.
4. **Compare it against the baseline.** The instructor publishes a classical
   baseline on the leaderboard, built from handcrafted image features, and your
   network has to beat it. Building your own version takes an afternoon and
   shows you what a whole-image statistic can and cannot see.
5. **Improve it.** Resolution first, then augmentation, architecture,
   ensembling. Change one thing per run.

## Write the split first

The same page appears in dozens of photographs, every layout exists in a
Hungarian and an English version typeset identically, and each photographer's
photos share a phone and a room. Split rows at random and near-identical photos
land in training and validation at the same time, and the score you report is
optimistic.

We measured it on this data with a ResNet-18 at 768 px, scoring the same model
four ways:

| validation scheme | RMSE |
|---|---|
| random 5-fold | 0.113 |
| folds by `group` | 0.136 |
| folds by `group_strict` | 0.143 |
| the held-out test set | **0.148** |

The random split is a fifth too good. `group`, in which no page and no
photographer appears twice, is still 8 % too good: the two language versions
of a layout sit in two neighbouring groups, and a network recognises the
layout. `group_strict` keeps both versions together, which is how the test set
was cut, and it lands on the test. The stronger the model, the more it profits
from every leak, so the mistake grows with your progress.

**Split by `group_strict`.** The training set has six strict units of ten pages
each, and each covers one or two document families, so which unit you hold out
matters: two of them are the only source of their family. The split therefore
has its own seed, separate from the model's, so that rerunning a model with
another seed does not move the validation photographs. `tests/test_splits.py`
asserts that no unit appears on both sides. It is a few lines, and it protects
every number you report this semester.

Implementing the random split too and measuring your own gap makes a far more
convincing paragraph in your report than a number we gave you.

## Things that will cost you if you get them wrong

**Augmentation that changes image quality.** Flips and small translations are
safe. Blur, brightness jitter and added noise change the very thing you are
predicting, so they corrupt the label. This is the most common way to make a
model quietly worse.

**Metadata as model input.** `page_id`, `family`, `font`, `size_pt`,
`photographer` and the rest exist only in `train.csv`; a test image is an image
and nothing else. Use the columns to split and to slice your error, never as
features.

**Measuring on `eval_ok = 0`.** Those 47 photographs were uploaded heavily
downscaled. Train on them if you like, but leave them out of every number you
report.

**Too little resolution.** At 384 px a ResNet-18 loses to the handcrafted
baseline; the defects that matter are a few pixels wide on a 2048 px frame.
Resize once into `data/work/` and start at 768.

**Reporting a single number.** RMSE tells you how well you did, not what to fix.
Break the error down by document family, language, font, font size and
photographer.

**Not fixing the seed.** You will compare dozens of runs. A difference smaller
than your run-to-run variance is not a result.

**Committing data or checkpoints.** `.gitignore` covers it, but check
`git status` before your first commit rather than after.

## Notes on the data

The photographs have their long side at 2048 px and no metadata. The fiducial
markers the labelling relied on have been painted out, so the four flat patches
near the page corners are not part of the document, and you cannot rectify the
page from them. The page edges are still there if you want to try.

The defects that matter most are the **local** ones: a smear across one column,
a crease through a paragraph. The same defect over text and over empty margin
looks nearly identical to a whole-image statistic and produces very different
labels. That is the core difficulty of this task, and it is why an average of
sharpness or brightness over the frame only gets you so far.

`train_annotations.csv` and `train_consensus.csv` hold human ratings of about a
third of the photographs, on a 1 to 5 scale, from several raters each. The
competition does not score them. Where people and the OCR engine disagree, and
whether the disagreement is structured, is an open question on data you helped
create.

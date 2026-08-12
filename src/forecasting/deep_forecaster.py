"""
deep_forecaster.py — Temporal Fusion Transformer for multi-horizon demand forecasting.

WHY TFT, AFTER PROPHET AND LIGHTGBM:
Prophet gave us an interpretable per-series baseline; LightGBM gave us a
single global model over hand-engineered lag/rolling features. TFT is a
different paradigm: an attention-based deep learning architecture that
learns temporal patterns directly from raw history through an LSTM
encoder, AND produces attention weights showing which past time steps and
which features mattered most for a given forecast. "Deep learning accuracy
with some interpretability" is why TFT is the reference architecture for
multi-horizon retail forecasting in industry.

WHY THIS RUNS ON THE LEGION (CUDA), NOT THE MACBOOK:
PyTorch Lightning's attention layers train meaningfully faster on a CUDA
GPU than on CPU or Apple's MPS backend (not all pytorch-forecasting ops
are MPS-optimized). The RTX 3060's 6GB VRAM is the binding constraint,
which is why hidden_size/batch_size are kept modest (see params.yaml)
rather than using TFT's larger reference configs.

DATA SHAPE TFT NEEDS, DIFFERENT FROM LIGHTGBM:
Unlike LightGBM (one row = one prediction, features carry all the history
signal directly), TFT wants a *time_idx* — one continuous integer per
calendar day per series — plus explicit encoder/decoder lengths. Features
are separated into three kinds:
  - static: per-series, never changes (family, city, store type)
  - known: known in advance for the forecast window (day of week,
    onpromotion — the retailer decides promotions ahead of time)
  - unknown: not known ahead of time (the target itself)
"""

from __future__ import annotations

from dataclasses import dataclass
from lightning.pytorch.callbacks import EarlyStopping, TQDMProgressBar
import numpy as np
import pandas as pd
import polars as pl
import lightning.pytorch as pl_lightning
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.encoders import NaNLabelEncoder
from pytorch_forecasting.metrics import QuantileLoss

STATIC_CATEGORICALS = ["family", "city", "state", "store_type", "cluster", "class", "perishable"]
KNOWN_CATEGORICALS = ["is_weekend", "is_holiday", "is_earthquake_period", "month"]
KNOWN_REALS = ["day_of_week", "day_of_month", "week_of_year", "days_to_payday", "onpromotion"]
GROUP_IDS = ["store_nbr", "item_nbr"]
TARGET = "unit_sales"


def prepare_tft_frame(df: pl.DataFrame) -> pd.DataFrame:
    """Convert the Phase 1 feature table into the shape TFT needs: adds a
    continuous integer time_idx (one per calendar day, shared across all
    series so every series can be aligned on the same encoder/decoder
    windows), and casts categorical/known columns to the right dtypes.

    NOTE: we deliberately do NOT reuse the lag/rolling columns from Phase 1
    feature_engineering here — TFT learns temporal patterns itself from raw
    `unit_sales` history via its encoder, so handing it pre-computed lags
    would be redundant (and risks the model just learning to copy a lag
    feature instead of using its attention mechanism properly).
    """
    select_cols = ["date", TARGET] + GROUP_IDS + ["type" if c == "store_type" else c for c in STATIC_CATEGORICALS] + KNOWN_CATEGORICALS + KNOWN_REALS
    pdf = df.select(select_cols).to_pandas()
    pdf = pdf.rename(columns={"type": "store_type"})

    pdf = pdf.sort_values("date")
    unique_dates = pdf["date"].sort_values().unique()
    date_to_idx = {d: i for i, d in enumerate(unique_dates)}
    pdf["time_idx"] = pdf["date"].map(date_to_idx)

    # group_ids in pytorch-forecasting must be strings
    for col in GROUP_IDS + STATIC_CATEGORICALS + KNOWN_CATEGORICALS:
        pdf[col] = pdf[col].astype(str)

    pdf[TARGET] = pdf[TARGET].astype(float)
    return pdf


def build_datasets(
    pdf: pd.DataFrame,
    max_encoder_length: int = 60,
    max_prediction_length: int = 28,
) -> tuple[TimeSeriesDataSet, TimeSeriesDataSet, pd.DataFrame]:
    """Build train/validation TimeSeriesDataSets with a time-based split.

    The validation set uses the LAST max_prediction_length days, same
    approach as the time-based split used for LightGBM — so results stay
    comparable across models.

    Series with fewer total rows than max_encoder_length + max_prediction_length
    are dropped BEFORE construction — they can never form a single valid
    training window anyway (TimeSeriesDataSet already silently excludes
    them from its sample index, as seen in the "N series/groups... not
    present in the dataset index" warning), but leaving them in the raw
    data passed to the constructor puts unusually short, edge-case sequences
    into the encoder/attention machinery's internal state. That's a known
    trigger for NaN in attention masking on some pytorch-forecasting
    versions, so we remove them up front rather than let the library figure
    it out mid-training.
    """
    training_cutoff = pdf["time_idx"].max() - max_prediction_length

    min_len = max_encoder_length + max_prediction_length
    group_sizes = pdf.groupby(GROUP_IDS).size()
    valid_groups = group_sizes[group_sizes >= min_len].index
    n_dropped = len(group_sizes) - len(valid_groups)
    if n_dropped > 0:
        pdf = pdf.set_index(GROUP_IDS).loc[valid_groups].reset_index()
    print(f"Dropped {n_dropped} series with fewer than {min_len} total rows "
          f"(cannot form a valid encoder+prediction window)")

    training = TimeSeriesDataSet(
        pdf[pdf["time_idx"] <= training_cutoff],
        time_idx="time_idx",
        target=TARGET,
        group_ids=GROUP_IDS,
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=STATIC_CATEGORICALS,
        time_varying_known_categoricals=KNOWN_CATEGORICALS,
        time_varying_known_reals=["time_idx"] + KNOWN_REALS,
        time_varying_unknown_reals=[TARGET],
        target_normalizer=GroupNormalizer(groups=GROUP_IDS),
        # NOTE: no transformation="softplus" here. softplus normalization
        # assumes a strictly non-negative target (it's meant for pure
        # sales-count data) — its transform is mathematically undefined for
        # negative inputs. Our unit_sales still legitimately contains
        # negative values (returns; recall the -6.0 minimum after Phase 1's
        # clipping), and even a single such row produces NaN once it flows
        # into the loss, which silently poisons the entire training run
        # (surfaces downstream as "Loss is not finite" then a cryptic
        # "does not require grad" RuntimeError on backward()). Plain
        # per-group normalization (mean/std) has no positivity assumption
        # and handles returns correctly.
        # WHY: with a large item catalog, some items only start appearing
        # (or stop appearing) partway through the year — e.g. a newly
        # stocked SKU whose entire sales history falls inside the last
        # `max_prediction_length` days, after the training cutoff. The
        # categorical encoders are fit ONLY on training-window data, so
        # without add_nan=True, encountering such an item while building
        # the validation set (which spans the full date range) raises a
        # hard KeyError. add_nan=True maps any never-seen-in-training
        # category to a shared "unknown" bucket instead of crashing —
        # standard practice for real (non-static) product catalogs.
        categorical_encoders={
            col: NaNLabelEncoder(add_nan=True)
            for col in GROUP_IDS + STATIC_CATEGORICALS + KNOWN_CATEGORICALS
        },
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )

    validation = TimeSeriesDataSet.from_dataset(training, pdf, predict=True, stop_randomization=True)
    return training, validation, pdf


@dataclass
class TFTResult:
    model: TemporalFusionTransformer
    trainer: pl_lightning.Trainer
    test_pred: np.ndarray
    test_true: np.ndarray


def fit_and_forecast(
    training: TimeSeriesDataSet,
    validation: TimeSeriesDataSet,
    max_epochs: int = 30,
    batch_size: int = 64,
    hidden_size: int = 32,
    attention_head_size: int = 4,
    dropout: float = 0.1,
    learning_rate: float = 0.0003,
    accelerator: str = "gpu",
    enable_progress_bar: bool = True,
    detect_anomaly: bool = False,
    num_workers: int = 0,
    early_stopping_patience: int = 4,
) -> TFTResult:
    """Fit TFT and forecast the validation window.

    accelerator="gpu" is the point of running this on the Legion — pass
    "cpu" only for quick plumbing checks on a machine without CUDA.

    enable_progress_bar=True by default now — a live per-batch progress bar
    plus per-epoch train/val loss, so a multi-hour run is visibly alive
    instead of a silent terminal. This is the single biggest fix for "is
    it stuck or just slow" — you can watch it move.

    num_workers controls parallel data loading. 0 (the safe default) is
    single-threaded and was the actual bottleneck behind multi-hour runs
    (PyTorch Lightning warns about exactly this). Raising it to e.g. 4 can
    meaningfully speed up training — BUT on Windows this is ONLY safe when
    the calling script has `if __name__ == "__main__":` guarding the entry
    point (Windows spawns worker processes by re-importing the script, and
    without the guard that reimport re-triggers everything from the top,
    which can hang or runaway-spawn). Only raise this in a real .py script
    with that guard, never in a `python -c "..."` one-liner.

    early_stopping_patience: training stops automatically once validation
    loss hasn't improved for this many epochs, instead of always running
    the full max_epochs — avoids burning hours on a run that already
    converged (or stalled) at epoch 6 of 15.

    learning_rate default lowered from pytorch-forecasting's usual 0.001 —
    TFT's attention+LSTM combination can be sensitive to a learning rate
    that's fine for simpler architectures, and a rate that's too high is a
    common, boring cause of loss diverging to NaN partway through training
    (as opposed to a bad input value, which would show up on batch one).

    detect_anomaly=True wraps training with autograd's anomaly detector,
    which pinpoints the EXACT operation that first produces a NaN/Inf
    gradient in the traceback, at the cost of much slower training. Only
    turn this on to diagnose a NaN that survives the fixes above — never
    leave it on for a real training run.
    """
    train_dataloader = training.to_dataloader(
        train=True, batch_size=batch_size, num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    val_dataloader = validation.to_dataloader(
        train=False, batch_size=batch_size, num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )

    model = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=learning_rate,
        hidden_size=hidden_size,
        attention_head_size=attention_head_size,
        dropout=dropout,
        hidden_continuous_size=hidden_size // 2,
        loss=QuantileLoss(),
        log_interval=10,
        reduce_on_plateau_patience=4,
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=early_stopping_patience, mode="min", verbose=True),
    ]
    if enable_progress_bar:
        callbacks.append(TQDMProgressBar(refresh_rate=10))

    trainer = pl_lightning.Trainer(
        max_epochs=max_epochs,
        accelerator=accelerator,
        devices=1,
        gradient_clip_val=0.1,
        enable_progress_bar=enable_progress_bar,
        enable_model_summary=enable_progress_bar,
        callbacks=callbacks,
    )
    with torch.autograd.set_detect_anomaly(detect_anomaly):
        trainer.fit(model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)

    # QuantileLoss produces multiple quantiles; index 3 is the median (0.5)
    # for pytorch-forecasting's default 7-quantile set — the point forecast.
    raw_predictions = model.predict(val_dataloader, mode="prediction", trainer_kwargs=dict(accelerator=accelerator))
    test_pred = raw_predictions.detach().cpu().numpy().flatten()

    test_true = torch.cat([y[0] for _, y in iter(val_dataloader)]).cpu().numpy().flatten()

    return TFTResult(model=model, trainer=trainer, test_pred=test_pred, test_true=test_true)

"""
diagnose_tft_nan.py — Find exactly what's producing NaN/Inf in the TFT
training data, on the real dataset that's actually failing.

Run: python scripts/diagnose_tft_nan.py
"""

from __future__ import annotations

import numpy as np
import torch

from src.data.loader import FavoritaLoader, FavoritaSubset
from src.data.feature_engineering import build_feature_table
from src.forecasting.deep_forecaster import prepare_tft_frame, build_datasets

loader = FavoritaLoader("data/raw")
df = loader.load_master(FavoritaSubset(
    store_nbr=[1, 2, 3],
    item_family="GROCERY I",
    date_start="2016-01-01",
    date_end="2016-12-31",
))
df = build_feature_table(df)

print("=" * 70)
print("STEP 1: Raw unit_sales statistics (post-clipping, pre-TFT)")
print("=" * 70)
print(df["unit_sales"].describe())
print()
print("Any null unit_sales?", df["unit_sales"].is_null().sum())

print()
print("=" * 70)
print("STEP 2: Per-(store,item) group stats — looking for degenerate groups")
print("=" * 70)
import polars as pl
group_stats = (
    df.group_by(["store_nbr", "item_nbr"])
    .agg(
        pl.col("unit_sales").std().alias("std"),
        pl.col("unit_sales").mean().alias("mean"),
        pl.col("unit_sales").min().alias("min"),
        pl.col("unit_sales").max().alias("max"),
        pl.len().alias("n_rows"),
    )
)
print("Groups with std == 0 (constant series):", group_stats.filter(pl.col("std") == 0).height)
print("Groups with std is null (only 1 row):", group_stats.filter(pl.col("std").is_null()).height)
print("Groups with n_rows < 5:", group_stats.filter(pl.col("n_rows") < 5).height)
print()
print("Most extreme max values:")
print(group_stats.sort("max", descending=True).head(5))
print()
print("Most extreme min values:")
print(group_stats.sort("min").head(5))

print()
print("=" * 70)
print("STEP 3: Check the KNOWN_REALS columns for anything unusual")
print("=" * 70)
for col in ["day_of_week", "day_of_month", "week_of_year", "days_to_payday", "onpromotion"]:
    print(f"{col}: min={df[col].min()}, max={df[col].max()}, nulls={df[col].is_null().sum()}")

print()
print("=" * 70)
print("STEP 4: Build the TFT dataset and inspect the FIRST raw batch tensors")
print("=" * 70)
pdf = prepare_tft_frame(df)
training, validation, pdf = build_datasets(pdf, max_encoder_length=60, max_prediction_length=28)
train_dataloader = training.to_dataloader(train=True, batch_size=64, num_workers=0)

x, y = next(iter(train_dataloader))
print("Batch keys:", list(x.keys()))
for key, tensor in x.items():
    if isinstance(tensor, torch.Tensor) and tensor.dtype.is_floating_point:
        has_nan = torch.isnan(tensor).any().item()
        has_inf = torch.isinf(tensor).any().item()
        if has_nan or has_inf:
            print(f"  *** {key}: NaN={has_nan}, Inf={has_inf}, shape={tensor.shape} ***")
        else:
            print(f"  {key}: OK (min={tensor.min().item():.3f}, max={tensor.max().item():.3f})")

target_tensor = y[0]
print()
print("Target (y) tensor: NaN =", torch.isnan(target_tensor).any().item(),
      "| Inf =", torch.isinf(target_tensor).any().item())
print("Target min/max:", target_tensor.min().item(), target_tensor.max().item())

print()
print("=" * 70)
print("STEP 5: One manual forward pass through the actual model (no training step)")
print("=" * 70)
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss

model = TemporalFusionTransformer.from_dataset(
    training, learning_rate=0.001, hidden_size=32, attention_head_size=4,
    dropout=0.1, hidden_continuous_size=16, loss=QuantileLoss(), log_interval=0,
)
model.eval()
with torch.no_grad():
    out = model(x)
    pred = out["prediction"]
    print("Model output NaN?", torch.isnan(pred).any().item(), "| Inf?", torch.isinf(pred).any().item())
    loss = model.loss(pred, y)
    print("Loss value:", loss.item() if hasattr(loss, "item") else loss)

"""
train_tft.py — Standalone script to train the TFT on real data.

Run: python -m scripts.train_tft

WHY A SCRIPT INSTEAD OF AN INLINE `python -c "..."` COMMAND:
1. Multi-line `-c` commands have been garbling in Git Bash (commands
   echoing back scrambled) — a real .py file sidesteps that entirely.
2. Windows requires an `if __name__ == "__main__":` guard around any code
   that uses DataLoader(num_workers > 0) — without it, worker processes
   re-import and re-run the whole script from the top, which can hang or
   spawn runaway processes. This script has that guard, so num_workers can
   be safely raised above 0 here (try NUM_WORKERS = 2 or 4 below if you
   want faster data loading — just don't do that in a `-c` one-liner).
"""

from __future__ import annotations

from src.data.loader import FavoritaLoader, FavoritaSubset
from src.data.feature_engineering import build_feature_table
from src.forecasting.deep_forecaster import prepare_tft_frame, build_datasets, fit_and_forecast
from src.forecasting.evaluator import evaluate

# ---- config — edit these to change the run ----
STORE_NBRS = [1, 2, 3]
ITEM_FAMILY = "GROCERY I"
DATE_START = "2016-01-01"
DATE_END = "2016-12-31"
MAX_ENCODER_LENGTH = 60
MAX_PREDICTION_LENGTH = 28
MAX_EPOCHS = 15
BATCH_SIZE = 64
HIDDEN_SIZE = 32
ATTENTION_HEAD_SIZE = 4
EARLY_STOPPING_PATIENCE = 4
NUM_WORKERS = 4  # safe to raise (e.g. 2-4) ONLY because this script has the __main__ guard below


def main() -> None:
    loader = FavoritaLoader("data/raw")
    df = loader.load_master(FavoritaSubset(
        store_nbr=STORE_NBRS,
        item_family=ITEM_FAMILY,
        date_start=DATE_START,
        date_end=DATE_END,
    ))
    df = build_feature_table(df)

    pdf = prepare_tft_frame(df)
    print("TFT frame shape:", pdf.shape)

    training, validation, pdf = build_datasets(
        pdf, max_encoder_length=MAX_ENCODER_LENGTH, max_prediction_length=MAX_PREDICTION_LENGTH
    )
    print("Training samples:", len(training), "| Validation samples:", len(validation))

    result = fit_and_forecast(
        training, validation,
        max_epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
        hidden_size=HIDDEN_SIZE, attention_head_size=ATTENTION_HEAD_SIZE,
        accelerator="gpu", num_workers=NUM_WORKERS,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
    )

    print()
    print("=" * 50)
    print("FINAL RESULT:", evaluate(result.test_true, result.test_pred).summary())
    print("=" * 50)


if __name__ == "__main__":
    main()

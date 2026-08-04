"""
generate_sample_data.py — Creates a small synthetic dataset with the EXACT
schema of the real Favorita CSVs, so we can write and test the loader before
the real dataset is downloaded.

This is a pipeline-validation fixture, not real data — none of the sales
numbers mean anything business-wise. It exists purely so loader.py can be
proven correct on a small, fast dataset first.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(out_dir: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    stores = pd.DataFrame({
        "store_nbr": [1, 2, 3],
        "city": ["Quito", "Guayaquil", "Cuenca"],
        "state": ["Pichincha", "Guayas", "Azuay"],
        "type": ["A", "B", "C"],
        "cluster": [13, 8, 3],
    })
    stores.to_csv(out_dir / "stores.csv", index=False)

    families = ["GROCERY I", "BEVERAGES"]
    items = []
    item_nbr = 100000
    for fam in families:
        for _ in range(10):
            items.append({
                "item_nbr": item_nbr,
                "family": fam,
                "class": rng.integers(1000, 1010),
                "perishable": rng.integers(0, 2),
            })
            item_nbr += 1
    items_df = pd.DataFrame(items)
    items_df.to_csv(out_dir / "items.csv", index=False)

    dates = pd.date_range("2016-01-01", "2016-12-31", freq="D")

    oil_price = 40 + np.cumsum(rng.normal(0, 0.3, len(dates)))
    oil_df = pd.DataFrame({"date": dates, "dcoilwtico": oil_price})
    oil_df = oil_df[oil_df["date"].dt.weekday < 5]  # oil only recorded on weekdays
    oil_df.to_csv(out_dir / "oil.csv", index=False)

    holiday_dates = pd.to_datetime(["2016-01-01", "2016-05-01", "2016-05-24", "2016-12-25"])
    holidays_df = pd.DataFrame({
        "date": holiday_dates,
        "type": ["Holiday"] * len(holiday_dates),
        "locale": ["National"] * len(holiday_dates),
        "locale_name": ["Ecuador"] * len(holiday_dates),
        "description": ["Sample holiday"] * len(holiday_dates),
        "transferred": [False, False, True, False],
    })
    holidays_df.to_csv(out_dir / "holidays_events.csv", index=False)

    rows = []
    for store_nbr in stores["store_nbr"]:
        for _, item in items_df.iterrows():
            base_level = rng.uniform(5, 30)
            promo_days = set(
                rng.choice(len(dates), size=int(len(dates) * 0.08), replace=False)
            )
            for i, d in enumerate(dates):
                weekly = 1 + 0.3 * np.sin(2 * np.pi * d.weekday() / 7)
                on_promo = i in promo_days
                promo_lift = 1.4 if on_promo else 1.0
                noise = rng.normal(0, 2)
                sales = max(0, base_level * weekly * promo_lift + noise)
                rows.append({
                    "date": d,
                    "store_nbr": store_nbr,
                    "item_nbr": item["item_nbr"],
                    "unit_sales": round(sales, 2),
                    "onpromotion": on_promo,
                })
    train_df = pd.DataFrame(rows)
    train_df.to_csv(out_dir / "train.csv", index=False)

    txn_rows = []
    for store_nbr in stores["store_nbr"]:
        for d in dates:
            txn_rows.append({
                "date": d,
                "store_nbr": store_nbr,
                "transactions": int(rng.uniform(500, 2000)),
            })
    pd.DataFrame(txn_rows).to_csv(out_dir / "transactions.csv", index=False)

    print(f"Synthetic sample written to {out_dir}")
    print(f"  train.csv: {len(train_df)} rows "
          f"({len(stores)} stores x {len(items_df)} items x {len(dates)} days)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw_sample")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(Path(args.out), seed=args.seed)

"""
validator.py — Data quality checks run right after loading.

WHY: a bad parallel-trends check in Phase 3 is much harder to debug than
a bad input row here. Catching data issues loudly at load time is cheaper
than debugging a biased causal estimate three phases later.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import polars as pl

logger = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    n_rows: int
    n_negative_sales: int
    n_duplicate_keys: int
    n_null_dates: int
    date_gaps: list[str] = field(default_factory=list)
    passed: bool = True

    def summary(self) -> str:
        lines = [
            f"rows: {self.n_rows}",
            f"negative unit_sales rows: {self.n_negative_sales}",
            f"duplicate (store, item, date) rows: {self.n_duplicate_keys}",
            f"null dates: {self.n_null_dates}",
            f"date gaps detected: {len(self.date_gaps)}",
            f"PASSED: {self.passed}",
        ]
        return "\n".join(lines)


def validate_master_table(
    df: pl.DataFrame,
    key_cols: tuple[str, ...] = ("store_nbr", "item_nbr", "date"),
    target_col: str = "unit_sales",
) -> ValidationReport:
    n_rows = df.height

    # unit_sales CAN legitimately be negative (returns) — we log it rather
    # than fail, but a report that never checks this is how "returns" quietly
    # gets miscoded as "demand" in downstream models.
    n_negative = df.filter(pl.col(target_col) < 0).height

    n_duplicates = n_rows - df.select(list(key_cols)).n_unique()
    n_null_dates = df.filter(pl.col("date").is_null()).height
    gaps = _find_date_gaps(df)

    passed = n_duplicates == 0 and n_null_dates == 0

    report = ValidationReport(
        n_rows=n_rows,
        n_negative_sales=n_negative,
        n_duplicate_keys=n_duplicates,
        n_null_dates=n_null_dates,
        date_gaps=gaps,
        passed=passed,
    )
    logger.info("Validation report:\n%s", report.summary())
    return report


def _find_date_gaps(df: pl.DataFrame, date_col: str = "date") -> list[str]:
    """Return any missing calendar dates between the min and max date present."""
    if df.height == 0:
        return []
    dates = df.select(date_col).unique().sort(date_col)
    full_range = pl.date_range(
        dates[date_col].min(), dates[date_col].max(), interval="1d", eager=True
    )
    present = set(dates[date_col].to_list())
    missing = [str(d) for d in full_range if d not in present]
    return missing

import pandas as pd
from typing import Tuple
from dataclasses import dataclass
from sklearn.model_selection import train_test_split
from src.config import setup_logger, log_call

logger = setup_logger()

@dataclass
class ProportionRatio:
    train_ratio: float
    val_ratio: float
    test_ratio: float

    def __post_init__(self):
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Train/Val/Test ratios must sum to 1.0, got {total:.4f}"
            )


class DataDivider:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    @log_call(logger)
    def divide(
        self,
        df: pd.DataFrame,
        p: ProportionRatio,
        stratify_col: str | None = "s2_cell_id",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        stratify_series = None
        if stratify_col is not None and stratify_col in df.columns:
            # Stratification requires every class to have at least 2 samples.
            counts = df[stratify_col].value_counts(dropna=False)
            if (counts < 2).any():
                logger.warning(
                    "Cannot stratify first split on '%s': classes with <2 samples found. Falling back to random split.",
                    stratify_col,
                )
            else:
                stratify_series = df[stratify_col]

        try:
            train, tmp = train_test_split(
                df,
                test_size=1 - p.train_ratio,
                random_state=self.random_state,
                shuffle=True,
                stratify=stratify_series,
            )
        except ValueError as exc:
            logger.warning("First split stratification failed (%s). Falling back to random split.", exc)
            train, tmp = train_test_split(
                df,
                test_size=1 - p.train_ratio,
                random_state=self.random_state,
                shuffle=True,
            )

        relative_val = p.val_ratio / (p.val_ratio + p.test_ratio)

        stratify_tmp = None
        if stratify_col is not None and stratify_col in tmp.columns:
            tmp_counts = tmp[stratify_col].value_counts(dropna=False)
            if (tmp_counts < 2).any():
                logger.warning(
                    "Cannot stratify second split on '%s': classes with <2 samples in temp split. Falling back to random split.",
                    stratify_col,
                )
            else:
                stratify_tmp = tmp[stratify_col]

        try:
            val, test = train_test_split(
                tmp,
                test_size=1 - relative_val,
                random_state=self.random_state,
                shuffle=True,
                stratify=stratify_tmp,
            )
        except ValueError as exc:
            logger.warning("Second split stratification failed (%s). Falling back to random split.", exc)
            val, test = train_test_split(
                tmp,
                test_size=1 - relative_val,
                random_state=self.random_state,
                shuffle=True,
            )

        return train.reset_index(drop=True), val.reset_index(
            drop=True), test.reset_index(drop=True)


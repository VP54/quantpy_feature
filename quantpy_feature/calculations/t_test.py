import polars as pl
import numpy as np
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy
from scipy.stats import t


def calc_crit_t_test_value(alpha: float, degrees_of_freedom: int) -> float:
    """Calculate the critical t-value for a given significance level and degrees of freedom."""
    return t.ppf(1 - alpha / 2, degrees_of_freedom)


@cast_to_lazy
def calc_rolling_t_test_values(
    df: pl.LazyFrame, t_crit: float, col: str, h0_mean: int | float, window: int = 20
) -> pl.LazyFrame:
    df = (
        df.with_columns(
            pl.col(col).rolling_std(window_size=window).over("ticker").alias("volatility"),
            pl.col(col).rolling_mean(window_size=window).over("ticker").alias("mean_returns"),
        )
        .with_columns(
            t_test=(pl.col("mean_returns") - h0_mean) / pl.col("volatility") * np.sqrt(window)
        )
    )
    return df

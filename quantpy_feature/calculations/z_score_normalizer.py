from typing import Literal
import polars as pl

from quantpy_feature.calculations import calc_rolling_value


def add_eps(df: pl.DataFrame | pl.LazyFrame, col_name: str) -> pl.DataFrame | pl.LazyFrame:
    EPS = 1e-9
    df = (
        df.with_columns(
            pl.when(pl.col(col_name) == 0)
            .then(pl.lit(EPS))
            .otherwise(pl.col(col_name))
            .alias(col_name)
        )
    )
    return df


def ffill_col(df: pl.DataFrame | pl.LazyFrame, col_name: str, over_col: str) -> pl.DataFrame | pl.LazyFrame:
    df = (
        df
        .with_columns(
            pl.when(pl.col(col_name) == 0).then(None).otherwise(pl.col(col_name))
        )
        .with_columns(
            pl.col(col_name).fill_null(strategy="forward").over(over_col).alias(col_name)
        )
    )
    return df


def set_to_zero(df: pl.DataFrame | pl.LazyFrame, col_name, std_col) -> pl.DataFrame | pl.LazyFrame:
    df = (
        df
        .with_columns(
            pl.when(pl.col(std_col) == 0)
            .then(0)
            .otherwise(pl.col(col_name))
            .alias(col_name)
        )
    )
    return df


def z_score_scaler(
    df: pl.DataFrame | pl.LazyFrame,
    col_name: str,
    window: int | list[int],
    zero_std_method: Literal["epsilon", "set_to_zero", "ffill"],
    over_col: str = "ticker",
) -> pl.DataFrame | pl.LazyFrame:
    """
    Example:
    -------
        df = z_score_scaler(df=df, col_name="prev_vwap_close_distance", window=10, over_col="ticker", zero_std_method="ffill")

    Formula:
    -------

        Rolling_std = Rolling_std(value)

        if zero_std_method in ["epsilon", "ffill"]:
            do epsilon | ffill

        zscore = value - Rolling_mean(value) / Rolling_std(value)

        if zero_std_method in ["set_to_zero"]:
            do set_to_zero

    """

    if zero_std_method not in ["epsilon", "ffill", "set_to_zero"]:
        raise ValueError("zero_std_method must be 'epsilon', 'ffill', or 'set_to_zero'")

    roll_mean_col_name = f"{col_name}_roll_mean"
    roll_std_col_name = f"{col_name}_roll_std"
    z_score_col_name = f"{col_name}_z_score"

    df = calc_rolling_value(df=df, window=window, transformation="mean", over_col=over_col, col_name=col_name, output_col=roll_mean_col_name)
    df = calc_rolling_value(df=df, window=window, transformation="std", over_col=over_col, col_name=col_name, output_col=roll_std_col_name)

    if zero_std_method == "epsilon":
        df = add_eps(df, col_name=roll_std_col_name)
    elif zero_std_method == "ffill":
        df = ffill_col(df, col_name=roll_std_col_name, over_col=over_col)

    df = (
        df
        .with_columns(
            _col_minus_mean = (pl.col(col_name).over(over_col) - pl.col(roll_mean_col_name).over(over_col))
        )
        .with_columns(
            (pl.col("_col_minus_mean").over(over_col) / pl.col(roll_std_col_name).over(over_col)).alias(z_score_col_name)
        )
        .drop("_col_minus_mean")
    )
    if zero_std_method == "set_to_zero":
        df = set_to_zero(df, col_name=roll_std_col_name, std_col=roll_std_col_name)

    return df





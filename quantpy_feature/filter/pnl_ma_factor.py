import polars as pl


def pnl_ema_exit_factor(
    df: pl.DataFrame,
    ret_col: str,
    pnl_col: str = "pnl",
    sort_col: str = "timestamp",
    window: int=10,
    shift: int=1,
) -> pl.DataFrame:
    """Calculate pnl MA(window) and flag rows that satisfy: PnL > PnL.MA(window).

    Args:
    ----
        pnl_col (str, optional): PnL column name. Defaults to "pnl".
        df (pl.DataFrame): Polars DataFrame containing PnL data.
        window (int, optional): Window size of moving average. Defaults to 10.

    Returns:
    -------
        pl.DataFrame: Polars DataFrame containing PnL data.
    """
    pnl_exit_col_name = f"pnl_ma_exit_factor_{window}"
    df = (
        df
        .sort(sort_col, descending=False)
        .with_columns(
            pl.col(pnl_col).shift(shift).rolling_mean(window).alias(pnl_exit_col_name),
        )
        .with_columns(
            pl.when(
                pl.col(pnl_col) > pl.col(pnl_exit_col_name)
            )
            .then(
                pl.lit(ret_col)
            )
            .otherwise(
                pl.lit(1)
            )
            .alias(f"pnl_ma_factor_{window}")
        )
    )

    return df

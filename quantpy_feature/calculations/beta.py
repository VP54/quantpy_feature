import polars as pl

from quantpy_feature.decorators.change_to_lazy import cast_to_lazy
from quantpy_feature.calculations import calc_rolling_value


@cast_to_lazy
def calc_rolling_beta(
    df: pl.DataFrame | pl.LazyFrame,
    col: str = "log_returns",
    window: int = 20,
    over_col: str = "ticker",
    market_tickers: list[str] = ["BTC"],
    datetime_col: str = "datetime",
) -> pl.LazyFrame:
    """Calculate rolling beta against an aggregated market return series.

    The market return is constructed as the equal-weighted mean return
    of the specified market tickers at each datetime.

    Formula:
        market_return_t = mean(asset_return_t for market_tickers)

        covariance = E[asset * market] - E[asset] * E[market]

        variance = E[market^2] - E[market]^2

        beta = covariance / variance

    Args:
        df: Input DataFrame or LazyFrame.
        col: Asset return column.
        window: Rolling window size.
        over_col: Column defining independent time series.
        market_tickers: Tickers used to construct the market return.
        datetime_col: Column defining the time dimension.

    Returns:
        LazyFrame with the rolling beta feature.
    """

    market_tickers = [market_tickers] if isinstance(market_tickers, str) else market_tickers

    market_df = (
        df
        .filter(pl.col(over_col).is_in(market_tickers))
        .group_by(datetime_col)
        .agg(pl.col(col).mean().alias("market_returns"))
    )

    df = df.join(market_df, on=datetime_col, how="left",)

    df = df.with_columns(
        asset_market=pl.col(col) * pl.col("market_returns"),
        market_squared=pl.col("market_returns").pow(2),
    )

    df = calc_rolling_value(df=df, col_name="asset_market", window=window, over_col=over_col, transformation="mean", output_col="asset_market_mean")
    df = calc_rolling_value(df=df, col_name=col, window=window, over_col=over_col, transformation="mean", output_col="asset_mean")
    df = calc_rolling_value(df=df, col_name="market_returns", window=window, over_col=over_col, transformation="mean", output_col="market_mean",)
    df = calc_rolling_value(df=df, col_name="market_squared", window=window, over_col=over_col, transformation="mean", output_col="market_squared_mean",)

    covariance = pl.col("asset_market_mean") - pl.col("asset_mean") * pl.col("market_mean")
    market_variance = pl.col("market_squared_mean") - pl.col("market_mean").pow(2)

    return (
        df
        .with_columns(beta=(covariance / market_variance.clip(lower_bound=1e-12)))
        .rename({"beta": f"beta_{window}"})
        .drop(
            "market_returns",
            "asset_market",
            "market_squared",
            "asset_market_mean",
            "asset_mean",
            "market_mean",
            "market_squared_mean",
        )
    )


@cast_to_lazy
def calc_rolling_beta_asymmetry(
    df: pl.DataFrame | pl.LazyFrame,
    col: str = "log_returns",
    window: int = 20,
    over_col: str = "ticker",
    market_tickers: list[str] = ["BTC"],
    datetime_col: str = "datetime",
) -> pl.LazyFrame:
    """Calculate rolling upside/downside beta asymmetry.

    beta_asymmetry is defined as beta_up - beta_down, where beta_up
    and beta_down are estimated from positive and negative market
    returns, respectively.

    Args:
        df: Input DataFrame or LazyFrame.
        col: Asset return column.
        window: Rolling window size.
        over_col: Column defining independent time series.
        market_tickers: Tickers used to construct the market return.
        datetime_col: Column defining the time dimension.

    Returns:
        LazyFrame with the rolling beta asymmetry feature.
    """

    if isinstance(market_tickers, str):
        market_tickers = [market_tickers]

    market = (
        df.filter(pl.col(over_col).is_in(market_tickers))
        .group_by(datetime_col)
        .agg(pl.col(col).mean().alias("market"))
    )

    df = (
        df.join(market, on=datetime_col, how="left")
        .sort([over_col, datetime_col])
    )

    stats = []
    for suffix, condition in [
        ("up", pl.col("market") > 0),
        ("down", pl.col("market") < 0),
    ]:
        for name, expr in {
            "xy": pl.col(col) * pl.col("market"),
            "x": pl.col(col),
            "y": pl.col("market"),
            "y2": pl.col("market").pow(2),
        }.items():
            stats.append(
                pl.when(condition)
                .then(expr)
                .otherwise(None)
                .rolling_mean(window, min_samples=1)
                .over(over_col)
                .alias(f"{name}_{suffix}")
            )

    df = df.with_columns(stats)

    beta_up = (
        (pl.col("xy_up") - pl.col("x_up") * pl.col("y_up"))
        / (pl.col("y2_up") - pl.col("y_up").pow(2)).clip(lower_bound=1e-12)
    )

    beta_down = (
        (pl.col("xy_down") - pl.col("x_down") * pl.col("y_down"))
        / (pl.col("y2_down") - pl.col("y_down").pow(2)).clip(lower_bound=1e-12)
    )

    return (
        df.with_columns(
            (beta_up - beta_down).alias(f"beta_asymmetry_{window}")
        )
        .drop(
            "market",
            *[
                f"{name}_{suffix}"
                for suffix in ("up", "down")
                for name in ("xy", "x", "y", "y2")
            ],
        )
    )
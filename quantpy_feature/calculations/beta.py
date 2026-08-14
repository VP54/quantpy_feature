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

    Formula:
        beta_up = Cov(asset, market | market > 0) / Var(market | market > 0)
        beta_down = Cov(asset, market | market < 0) / Var(market | market < 0)

        beta_asymmetry = beta_up - beta_down

    Positive values indicate higher beta during market up moves.
    Negative values indicate higher beta during market down moves.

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

    market_tickers = (
        [market_tickers] if isinstance(market_tickers, str) else market_tickers
    )

    market_df = (
        df.filter(pl.col(over_col).is_in(market_tickers))
        .group_by(datetime_col)
        .agg(pl.col(col).mean().alias("market_returns"))
    )

    df = (
        df
        .join(market_df, on=datetime_col, how="left")
        .with_columns(
            asset_market=pl.col(col) * pl.col("market_returns"),
            market_squared=pl.col("market_returns").pow(2),
        )
    )

    for condition, suffix in [
        (pl.col("market_returns") > 0, "up"),
        (pl.col("market_returns") < 0, "down"),
    ]:
        df = df.with_columns(
            pl.when(condition).then(pl.col("asset_market")).otherwise(None).alias(f"asset_market_{suffix}"),
            pl.when(condition).then(pl.col(col)).otherwise(None).alias(f"asset_{suffix}"),
            pl.when(condition).then(pl.col("market_returns")).otherwise(None).alias(f"market_{suffix}"),
            pl.when(condition).then(pl.col("market_squared")).otherwise(None).alias(f"market_squared_{suffix}"),
        )

        for value_col in [
            f"asset_market_{suffix}",
            f"asset_{suffix}",
            f"market_{suffix}",
            f"market_squared_{suffix}",
        ]:
            df = calc_rolling_value(
                df=df,
                col_name=value_col,
                window=window,
                over_col=over_col,
                transformation="mean",
                output_col=f"{value_col}_mean",
            )

    beta_up = (
        (pl.col("asset_market_up_mean") - pl.col("asset_up_mean") * pl.col("market_up_mean"))
        / (pl.col("market_squared_up_mean") - pl.col("market_up_mean").pow(2)).clip(lower_bound=1e-12)
    )

    beta_down = (
        (pl.col("asset_market_down_mean") - pl.col("asset_down_mean") * pl.col("market_down_mean"))
        / (pl.col("market_squared_down_mean") - pl.col("market_down_mean").pow(2)).clip(lower_bound=1e-12)
    )

    return (
        df
        .with_columns(
            beta_asymmetry=(beta_up - beta_down).alias(f"beta_asymmetry_{window}")
        )
        .drop(
            "market_returns",
            "asset_market",
            "market_squared",
            "asset_market_up",
            "asset_up",
            "market_up",
            "market_squared_up",
            "asset_market_down",
            "asset_down",
            "market_down",
            "market_squared_down",
            "asset_market_up_mean",
            "asset_up_mean",
            "market_up_mean",
            "market_squared_up_mean",
            "asset_market_down_mean",
            "asset_down_mean",
            "market_down_mean",
            "market_squared_down_mean",
        )
    )

import datetime
import polars as pl
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy
from quantpy_feature.decorators.time_fn import time_operation_duration_in_seconds
from quantpy_feature.realtime.parse_realtime_prices import parse_ccxt_prices


@time_operation_duration_in_seconds("Concatenate current and past OHLCV prices")
def concat_current_and_past_OHLCV(
    data, current_prices, logger
) -> dict[str, pl.DataFrame]:
    concatenated_data = {}
    for ticker, df in data.items():
        try:
            current_time = int(datetime.datetime.now().timestamp())
            current_price = current_prices[ticker]
            temp_df = pl.DataFrame(
                {"close": current_price, "time": current_time, "ticker": ticker}
            ).with_columns(
                pl.from_epoch(pl.col("time"), time_unit="s").alias("datetime")
            )
            concated_df = pl.concat([temp_df, df], how="diagonal_relaxed")
            concatenated_data[ticker] = concated_df
        except Exception as e:
            logger.warning(f"Exception occurred: {e}")
    return concatenated_data


@time_operation_duration_in_seconds("Concatenate current and past OHLCV prices")
@cast_to_lazy
def concat_current_and_past_OHLCV_agg(
    df: pl.DataFrame,
    current_prices: dict[str, dict],
    logger,
    current_datetime: datetime.datetime=None,
) -> pl.LazyFrame:
    """Concat data from realtime layer and actual layer.

    Args:
    ----
        df: pl.DataFrame
        current_prices: dict[str, dict] - 
        logger - 
        current_datetime: datetime.datetime = None
    Returns:
    -------
        pl.LazyFrame
    """
    current_datetime = current_datetime or datetime.datetime.now()
    realtime_df = parse_ccxt_prices(current_prices=current_prices)
    realtime_df = realtime_df.with_columns(datetime=pl.lit(current_datetime))
    concat_df = pl.concat([realtime_df, df], how="diagonal_relaxed").sort("datetime", descending=False)
    return concat_df

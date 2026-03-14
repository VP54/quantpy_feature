import polars as pl
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


@cast_to_lazy
def calc_volume_in_usd(
    df: pl.LazyFrame | pl.DataFrame,
    close_col: str="close",
    volume_col: str="volume",
    output_col: str="volume_usd"
) -> pl.DataFrame:
    """Calculate volume in USD from volume in crypto anc close price.

    Args:
    ----
        df: (pl.DataFrame) - OHLCV DataFrame
        close_col: (str) - close column. default: close
        volume_col: (str) - volume column. default: volume
        output_col: (str) - output column. default: volume_usd

    Returns:
    -------
        pl.DataFrame -> OHLCV DataFrame
    """
    df = (
        df.with_columns(
            (pl.col(close_col) * pl.col(volume_col)).alias(output_col)
        )
    )
    return df
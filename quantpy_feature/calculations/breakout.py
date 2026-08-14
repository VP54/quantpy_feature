
import polars as pl

from quantpy_feature.calculations.rolling_value import calc_rolling_value
from quantpy_feature.decorators import cast_to_lazy


@cast_to_lazy
def get_local_maxima_ix(df: pl.DataFrame, window: int, col: str, transformation: str) -> pl.DataFrame:
    """Calculate ix (num rows) from recent transformation (max, min).
    
    This pretty much calculates breakout factor.

    Args:
        df (pl.DataFrame) - 
        window (int)
        col (str)
        transformation (str)

    Returns:
        pl.DataFrame
    """
    df = calc_rolling_value(df=df, col_name=col, window=window, transformation = f"{transformation}")
    df = (
        df
        .with_columns(
            idx = pl.cum_count("ticker").over("ticker")
        )
        .with_columns(
            pl.when(

                pl.col(col) == pl.col(f"rolling_{transformation}_{window}")
            )
            .then(pl.col("idx")).otherwise(None).alias(f"maximum_{window}")
        )
        .with_columns(
            pl.col(f"maximum_{window}").forward_fill().over("ticker")
        )
        .with_columns(
            (pl.col("idx") - pl.col(f"maximum_{window}")).alias(f"since_{transformation}_{col}")
        )
    )
    return df
import pandas as pd
import polars as pl
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


@cast_to_lazy
def clip_polars(
    df: pl.LazyFrame | pl.DataFrame,
    col: str,
    min: int,
    max: int,
    inverse: bool = False
) -> pl.LazyFrame:
    """Clip signal values in a column to a specified range.

    Applies a clipping operation to the given column, restricting values
    between `min` and `max`. Optionally inverts the result.

    Args:
    ----
        df (pl.LazyFrame | pl.DataFrame):
            Input Polars DataFrame or LazyFrame.

        col (str):
            Name of the column to clip.

        min (int):
            Minimum allowed value.

        max (int):
            Maximum allowed value.

        inverse (bool, optional):
            If True, multiplies the clipped values by -1.
            Defaults to False.

    Returns:
    -------
        pl.LazyFrame:
            DataFrame with an added (or replaced) column
            'clipped_position' containing the clipped values.
    """

    expr = pl.col(col).clip(min, max)

    if inverse:
        expr = -expr

    return df.with_columns(
        expr.alias("clipped_position")
    )



def clip_pandas(df: pd.DataFrame, col: str, min: int, max: int, inverse: bool=False) -> pd.DataFrame:
    """Clip signal to position from min to max value.
    
    Args:
    ----
        df: pd.DataFrame
        col (str) - col to clip
        min (int) - minimum value
        max (int) - maximum value
    
    Returns:
    -------
        pd.DataFrame
    """
    df['clipped_position'] = df[col].clip(min, max)
    if inverse: df['clipped_position'] = -1 * df['clipped_position']
    return df

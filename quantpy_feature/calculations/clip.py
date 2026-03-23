import pandas as pd
import polars as pl
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


@cast_to_lazy
def clip_polars(df: pl.LazyFrame | pl.DataFrame, min: int, max: int, inverse: bool=False) -> pl.LazyFrame:
    pass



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

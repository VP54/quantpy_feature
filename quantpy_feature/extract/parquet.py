import polars as pl
from quantpy_feature.decorators import cast_to_lazy


@cast_to_lazy
def load_parquet_local(path: str, sort_by: str | list[str] = "timestamp") -> pl.LazyFrame:
    """Load parquet file from local directory.

    Motivation:
    ----------
        - Loading files from local folder and doing some sorting caused some 
        discrepancies especially when forgotten to sort.
    
    Args:
    ----
        path: str 
        sort_by: str | list[str] -

    Returns:
    -------
        pl.LazyFrame
    """

    return pl.scan_parquet(source=path).sort(sort_by)

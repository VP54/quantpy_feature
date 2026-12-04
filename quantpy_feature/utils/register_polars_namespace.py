import polars as pl


def register_namespace(name: str, function):
    """
    Usage:
        def calc_quantiles(df: pl.DataFrame, col_name: str, n_bins: int = 10) -> pl.DataFrame:
            # Your implementation here
            pass
            
        register_namespace("quantiles", calc_quantiles)
        register_namespace("returns", calc_returns)
        register_namespace("ranking", calc_ranking)
        register_namespace("technical", calc_technical)
    
    """
    @pl.api.register_dataframe_namespace(name)
    class DataFrameMethod:
        def __init__(self, df):
            self._df = df

        def __call__(self, *args, **kwargs):
            return function(self._df, *args, **kwargs)

    @pl.api.register_lazyframe_namespace(name)
    class LazyFrameMethod:
        def __init__(self, df):
            self._df = df

        def __call__(self, *args, **kwargs):
            return function(self._df, *args, **kwargs)

import inspect
from functools import wraps
from typing import Callable
import polars as pl


def sort_by(func: Callable, by: str="timestamp", descending: bool=False):
    """Sort dataframe values.
    
    Args:
    ----
        func: Callable              - function to wrap around
        by: str = "timestamp"       - sort by column
        descending: bool = False    - order by descending or ascending
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        sig = inspect.signature(func)
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        if "df" in bound.arguments:
            df = bound.arguments["df"]
            if isinstance(df, pl.LazyFrame):
                bound.arguments["df"] = df.sort(by, descending=descending)

        return func(*bound.args, **bound.kwargs)
    return wrapper

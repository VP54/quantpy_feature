import inspect
from functools import wraps
import polars as pl

def cast_to_lazy(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        sig = inspect.signature(func)
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        if "df" in bound.arguments:
            df = bound.arguments["df"]
            if isinstance(df, pl.DataFrame):
                bound.arguments["df"] = df.lazy().sort(['timestamp']) if "timestamp" in df.columns else df.lazy().sort("datetime")

        return func(*bound.args, **bound.kwargs)
    return wrapper

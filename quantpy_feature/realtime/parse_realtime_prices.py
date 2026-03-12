import polars as pl
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


@cast_to_lazy
def parse_ccxt_prices(current_prices: dict[str, dict]) -> pl.LazyFrame:
    """Parse current CCXT prices.
    
    Args:
    ----
        current_prices: dict[str, dict] - current (last) prices from CCXT Exchange
    
    Returns:
    -------
        pl.LazyFrame
    """
    data = list(current_prices.values())
    return pl.LazyFrame(data).rename({"symbol": "ticker", "price": "close"})

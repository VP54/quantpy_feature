from typing import Literal
import polars as pl
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


RESAMPLE_TYPES: list[str] = ['custom']


class PolarsResampler:
    """Resample OHLCV data
    Usage:
    -----
        df = pl.scan_parquet("../data/data/gold/BTC_binance.parquet")
        r = PolarsResampler("R")
        df = r.resample(df, mins=30)
        print(df.collect())
    """
    def __init__(self, resample_type: Literal["custom"], custom_agg_columns: list[pl.Expr]=None):
        """Init method.
        
        Args:
        ----
            resample_type: str
        """
        self.resample_type = resample_type
        base_resample_columns = [
            pl.col("date").first(),
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
        ]

        self.agg_resample = base_resample_columns + custom_agg_columns if custom_agg_columns else base_resample_columns

        if resample_type not in RESAMPLE_TYPES:
            raise ValueError(f"INVALID resample_type input: {resample_type}. Should be from: {RESAMPLE_TYPES}")

    def _resample_custom_interval(
            self,
            df: pl.DataFrame,
            should_include_returns: bool=True,
            mins: int=15,
            **params
    ) -> pl.DataFrame:
        datetime_col = params.get("datetime_col", "timestamp")  # params.get("datetime_col", "datetime")
        mins = int(mins)
        agg_resample = self.agg_resample.copy()
        if should_include_returns: agg_resample.append(pl.col("returns").sum())
        df = (
            df.sort(datetime_col, descending=False)
            .set_sorted(datetime_col)
            .group_by_dynamic(datetime_col, every=f"{mins}m", closed="right", by="ticker")
            .agg(agg_resample)
        )
        return df

    @cast_to_lazy
    def resample(
        self,
        df: pl.DataFrame | pl.LazyFrame,
        **params
    ) -> pl.LazyFrame:
        """Resample OHLCV data.
        
        Args:
        ----
            df: pl.DataFrame - ohlcv data
            **params - params such as: 
                                        mins: int - interval to resample

        Returns:
        -------
            pl.DataFrame
        """
        funcs = {
            "custom": self._resample_custom_interval
        }
        sort_by = params.get("sort_by", "timestamp")
        df = df.sort(by=[sort_by])
        resample_func = funcs.get(self.resample_type)
        return resample_func(df, **params)


if __name__ == "__main__":
    # Example usage:
    import polars as pl
    df = pl.read_parquet("./quantpy_feature/data/ohlcv_backtest.parquet")
    r = PolarsResampler("custom", custom_agg_columns=[pl.col("rank_returns").first()])
    df = r.resample(df, mins=30)
    print(df.collect())

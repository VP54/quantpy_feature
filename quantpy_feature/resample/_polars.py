from typing import Literal
import polars as pl
from quantpy_feature.decorators import cast_to_lazy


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
            pl.col("timestamp").first(),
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
        datetime_col = params.get("datetime_col", "datetime")  # params.get("datetime_col", "datetime")
        mins = int(mins)
        agg_resample = self.agg_resample.copy()
        if should_include_returns: agg_resample.append(pl.col("returns").sum())
        df = (
            df.sort(datetime_col, descending=False)
            .set_sorted(datetime_col)
            .group_by_dynamic(datetime_col, every=f"{mins}m", closed="left", group_by="ticker", label="left", start_by="datapoint", period=f"{mins}m")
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
        sort_by = params.get("sort_by", "datetime")
        df = df.sort(by=[sort_by])
        resample_func = funcs.get(self.resample_type)
        return resample_func(df, **params)


from typing import Literal
import polars as pl
from quantpy_feature.decorators import cast_to_lazy
from quantpy_feature.utils.logger import Logger

RESAMPLE_TYPES: list[str] = ['custom']


class PolarsResamplerV2:
    """Resample OHLCV data
    Usage:
    -----
        df = pl.scan_parquet("../data/data/gold/BTC_binance.parquet")
        r = PolarsResampler("R",start_by="window")
        df = r.resample(df, mins=30)
        print(df.collect())
    """
    def __init__(self, resample_type: Literal["custom"], custom_agg_columns: list[pl.Expr]=None, start_by=None):
        """Init method.
        
        Args:
        ----
            resample_type: str
        """

        self.start_by = start_by or "datapoint"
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
        self.logger = Logger().get_logger("INFO")

        if resample_type not in RESAMPLE_TYPES:
            raise ValueError(f"INVALID resample_type input: {resample_type}. Should be from: {RESAMPLE_TYPES}")
        
    def _is_odd(self, df: pl.DataFrame | pl.LazyFrame) -> bool:
        """"""
        latest_hour = df.tail(1).with_columns(pl.col("datetime").dt.hour().alias("hour")).collect().to_dicts()[0]['hour']
        return bool(latest_hour % 2)
    
    def _add_hour_to_datetime_if_needed(self, df, mins) -> pl.DataFrame | pl.LazyFrame:
        if 60 < mins < 1440:
            # No need to subtract hours on days or sub-hour intervals
            df = (
                df
                .with_columns(datetime = pl.col("datetime") - pl.duration(hours = 1))
                .with_columns(pl.col("datetime").dt.date().alias("date"))
            )

        return df

    
    def _groupby_resample(self, df: pl.DataFrame, mins: int, **params) -> pl.DataFrame | pl.LazyFrame:
        """Resample data."""
        should_overwrite_datetime_odd = params.get("OVERWRITE_DATETIME_GROUPBY", False)
        datetime_col = params.get("datetime_col", "datetime")
        agg_resample = self.agg_resample.copy()
        _group = "ticker"
        start = self.start_by
        df = df.sort(datetime_col, descending=False)
        if self._is_odd(df=df):
            df = (
                df
                .group_by_dynamic(datetime_col, every=f"{mins}m", label="left", closed="left", start_by=start, group_by=_group, period=f"{mins}m")
                .agg(agg_resample)
            )
        else:
            df = (
                df
                .group_by_dynamic(datetime_col, every=f"{mins}m", label="left", closed="left", start_by=start, group_by=_group)
                .agg(agg_resample)
            )
            if should_overwrite_datetime_odd:
                self.logger.warning(
                    """Flag: OVERWRITE_DATETIME_GROUPBY is set to True. This means latest date has even hour (10 -> 10:59).
                    There also is a need for latest interval to be full (from 11:00 -> 12:59 (latest) to 10:00 -> 11:59).

                    """
                )
                df = self._add_hour_to_datetime_if_needed(df, mins=mins)
        return df

    def _resample_custom_interval(self, df: pl.DataFrame, should_include_returns: bool=True, mins: int=15, **params) -> pl.DataFrame | pl.LazyFrame:
        """Resample data given custom interval.
        
        Args:
            df (pl.DataFrame) - 
            should_include_returns (bool)
            mins (int)
            **params (dict) - datetime_col

        Returns:
            pl.DataFrame | pl.LazyFrame
        """
        mins = int(mins)
        df = self._groupby_resample(df=df, mins=mins, **params)

        if should_include_returns:
            from quantpy_feature.calculations import calc_past_rolling_rets_lazy
            df = calc_past_rolling_rets_lazy(
                df=df,
                intervals=1,
                close_col="close",
                should_log_transform=False,
                over_col="ticker",
                output_col = "returns"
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
                                        sort_by - timestamp
                                        datetime_col - set the datetime col
                                        OVERWRITE_DATETIME_GROUPBY - True/False -> Use this only if you need always the latest 
                                                                    interval to be full (full 10 bars for example 10h of 1h data.
                                                                    This way every decision has fresh data.)
                                        should_include_returns - True calculate returns

        Returns:
        -------
            pl.DataFrame
        """
        funcs = {
            "custom": self._resample_custom_interval
        }
        sort_by = params.get("sort_by", "datetime")
        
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

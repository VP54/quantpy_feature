import polars as pl
from quantpy_feature.backtest import BaseStrategyBacktester
from quantpy_feature.calculations import (
    shift_columns_lazy,
    calc_rolling_vwap,
    calc_rolling_value,
)
from quantpy_feature.models.backtest import BacktestConfig, SignalConfig, FeatureConfig


PolarsFrame = pl.DataFrame | pl.LazyFrame


from dataclasses import dataclass


@dataclass
class BacktestedDataFrames:
    pnl_df: PolarsFrame
    pre_grouped_df: PolarsFrame


class FormulaicBacktester(BaseStrategyBacktester):
    def __init__(self, ctx: BacktestConfig) -> None:
        self.ctx = ctx
        super().__init__()
    
    def _calculate_pnl(self, df: PolarsFrame) -> pl.LazyFrame | pl.DataFrame:
        df = df.sort("datetime", descending=False).with_columns(pnl=(1 + pl.col("strategy_returns")).cum_prod())
        return df
    
    def _apply_signal(self, df: PolarsFrame, signal_config: SignalConfig) -> PolarsFrame:
        """Calculate positions based on filters and signal definitions."""
        if signal_config.long is None and signal_config.short is None:
            raise ValueError("Both L/S conditions are None. Please provide at least one of them.")
        elif signal_config.long is None:  # apply short signal
            df = df.with_columns(pl.when(signal_config.short & signal_config.filters).then(-1).otherwise(0).alias("position"))
        elif signal_config.short is None:  # apply long signal
            df = df.with_columns(pl.when(signal_config.long & signal_config.filters).then(1).otherwise(0).alias("position"))
        else:  # apply L/S signal
            df = (
                df
                .with_columns(
                    pl.when(signal_config.long & signal_config.filters).then(1)
                    .when(signal_config.short & signal_config.filters).then(-1)
                    .otherwise(0)
                    .alias("position")
                )
            )

        return df

    def _account_for_slippage(self, df: PolarsFrame, position_col: str, return_col: str, output_col: str, over_col: str) -> PolarsFrame:
        return (
            df
            .with_columns(
                (pl.col(position_col) * pl.col(return_col)).alias(output_col)
            )
            .with_columns(
                pl.when(
                    pl.col(position_col) != pl.col(position_col).shift(1).over(over_col)
                )
                .then(
                    pl.col(output_col) - pl.col(position_col).abs() * self.ctx.slippage
                )
                .otherwise(pl.col(output_col))
                .alias(output_col)
            )
        )
            

    def _use_pnl_filter(self, df: PolarsFrame, signal_config: SignalConfig) -> PolarsFrame:
        """Use strategy momentum (==PnL) filter to run it when its doing well.
        
        Args:
            df (PolarsFrame)
            signal_config (SingalConfig)

        Returns:
            PolarsFrame
        """
        w = signal_config.pnl_filter_window
        df = calc_rolling_value(df=df, col_name="pnl", window=w, transformation="mean", over_col="datetime", ouput_col="pnl_ma")
        df = (
            df
            .sort("datetime", descending=False)
            .with_columns(
                pl.when(
                    pl.col("pnl").shift(1) > pl.col("pnl_ma").shift(1)
                )
                .then(
                    pl.lit(1)
                )
                .otherwise(
                    pl.lit(0)
                )
                .alias(
                    "position_pnl_filter"
                )
            )
        )
        return df
            
    def run_backtest(
        self,
        df: pl.DataFrame,
        signal_config: SignalConfig,
        feature_config: FeatureConfig,
        datetime_col: str="datetime"
    ) -> BacktestedDataFrames:
        """Run backtest of trading strategy given clear signal -> position mapping.
        
        Args:
            df (pl.DataFrame) - OHLCV dataframe
            signal_config (SignalConfig) - config with long/short/filter conditions
            feature_config (FeatureConfig) - what features should be calcualated
            datetime_col (str) - datetime column to sort by. Default: "datetime"

        Args:
            PolarsFrame
        """
        df = df.sort(datetime_col, descending=False)

        # TODO: Calculate features


        df = self._apply_signal(df=df, signal_config=signal_config)
        df = self._account_for_slippage(df=df, is_pnl_filter=False)
        df = self._account_for_slippage(df=df, position_col="position", return_col="returns", output_col="strategy_returns", over_col="ticker")

        grouped_df = (
            df
            .filter(
                pl.col("position") != 0  # Create mean only the returns I will be taking
            )
            .group_by(datetime_col)
            .agg(
                [
                    pl.col("strategy_returns").mean(),
                    pl.col("returns").mean()
                ]
            )
        )        

        grouped_df = self._calculate_pnl(df=grouped_df)
        if signal_config.pnl_filter_window:
            grouped_df = self._use_pnl_filter(df=grouped_df, signal_config=signal_config)
            grouped_df = self._account_for_slippage(df=grouped_df, position_col="position_pnl_filter", return_col="returns", output_col="pnl_filter_returns", over_col="datetime")
        
        return BacktestedDataFrames(pre_grouped_df=df, pnl_df=grouped_df)




if __name__ == "__main__":
    from datetime import datetime

    ctx = BacktestConfig(name="batcktest", slippage=0.2/100)
    backtester = FormulaicBacktester(ctx=ctx)

    df = pl.DataFrame(
        {
            "ticker": ["a", "a", "a", "a", "a", "a"],
            "datetime": [datetime(2026, 1, 1), datetime(2026, 1, 2), datetime(2026, 1, 3), datetime(2026, 1, 4), datetime(2026, 1, 5), datetime(2026, 1, 6)],
            "close": [1, 2, 3, 4, 5, 6],
            "other_close": [1, 2, 3, 4, 5, 6],
            "returns": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "volume": [1, 2, 3, 4, 5, 6],
            "volume_usd_quantile": [1, 2, 3, 4, 5, 6],
            "position": [0, 0, 0, 0, 0, 0]
        }
    )


    feature_cfg = FeatureConfig()
    signal_cfg = SignalConfig(
        long = (pl.col("close") > 1) | (pl.col("other_close") < 3),
        short = (pl.col("close") > 4) | (pl.col("other_close") < 5),
        filters = (pl.col("close") == 2)
    )

    _df = backtester.run_backtest(df=df, signal_config=signal_cfg, feature_config=feature_cfg, datetime_col="datetime")
    print(_df)

    feature_cfg = FeatureConfig()
    signal_cfg = SignalConfig(
        long = None,
        short = (pl.col("close") > 4) | (pl.col("other_close") < 5),
        filters = (pl.col("close").is_between(0, 5))
    )

    _df = backtester.run_backtest(df=df, signal_config=signal_cfg, feature_config=feature_cfg, datetime_col="datetime")
    print(_df)


    feature_cfg = FeatureConfig()
    signal_cfg = SignalConfig(
        long = (pl.col("close") > 2) | (pl.col("other_close") < 3),
        short = None,
        filters = (pl.col("close").is_between(0, 5))
    )

    _df = backtester.run_backtest(df=df, signal_config=signal_cfg, feature_config=feature_cfg, datetime_col="datetime")
    print(_df)

    feature_cfg = FeatureConfig()
    signal_cfg = SignalConfig(
        long = (pl.col("close") > 2) | (pl.col("other_close") < 4),
        short = (pl.col("close") > 4) | (pl.col("other_close") < 6),
        filters = None
    )

    _df = backtester.run_backtest(df=df, signal_config=signal_cfg, feature_config=feature_cfg, datetime_col="datetime")
    print(_df)


    try:
        feature_cfg = FeatureConfig()
        signal_cfg = SignalConfig(
            long = None,
            short = None,
            filters = (pl.col("close").is_between(0, 5))
        )
        _df = backtester.run_backtest(df=df, signal_config=signal_cfg, feature_config=feature_cfg, datetime_col="datetime")
    except ValueError as e:
        print(e)

import polars as pl
from dataclasses import dataclass, field


@dataclass
class BacktestConfig:
    """
    Example:
        BacktestConfig(name='BREAKOUT', slippage=0.2/100)
    """
    name: str | None
    slippage: float

@dataclass
class FeatureConfig:
    """
    Example:
        features=FeatureConfig(
                shifts=[
                    {"column": "close", "shift": 2},
                    {"column": "volume_usd_quantile", "shift": 1},
                ],
                rolling=[
                    {"column": "close", "window": 20, "func": "mean"},
                    {"column": "close", "window": 20, "func": "min"},
                    {"column": "close", "window": 20, "func": "max"},
                ],
                indicators={
                    "vwap": {"window":20},
                    "bollinger": {"window":20}
                }
            )
        )
    """
    shifts: list[dict] = field(default_factory=list)
    rolling: list[dict] = field(default_factory=list)
    indicators: dict = field(default_factory=dict)


@dataclass
class SignalConfig:
    """Signal Configuration
    Example:
        signal_config = SignalConfig(
            long=(
                (pl.col("close") > pl.col("rolling_high"))
                &
                (pl.col("volume") > pl.col("volume_ma"))
            ),

            short=(
                pl.col("close") < pl.col("rolling_low")
            ),

            filters=(
                pl.col("volume_usd_quantile") >= 3
            )
        )
    """
    long: pl.Expr | None = None
    short: pl.Expr | None = None
    filters: pl.Expr | None = None
    pnl_filter_window: int | None = None

    def __post_init__(self):
        if self.long is None and self.short is None:
            raise ValueError("Signal configuration is empty. Either long or short has to be filled out.")
            
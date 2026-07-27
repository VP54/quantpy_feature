from abc import ABC, abstractmethod


class BaseStrategyBacktester(ABC):
    def __init__(self):
        pass
    
    @abstractmethod
    def run_backtest(self):
        raise NotImplementedError("run_backtest() must be implemented in subclass")

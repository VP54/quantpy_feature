from typing import Literal
import os
import logging


class Logger(logging.LoggerAdapter):
    """
    Usage:
    -----
        os.environ['PURPOSE'] = "SPOT_BINANCE_OHLCV"
        os.environ['STAGE'] = "LOCAL"
        logger = Logger().get_logger(log_level="INFO", handler_type="file")
    """

    _instance = None
    _logger_adapter: logging.LoggerAdapter = None

    def __init__(self, *args, **kwargs) -> None:
        self.purpose = os.getenv("PURPOSE", "Unknown purpose")
        self.environment = os.getenv("ENVIRONMENT", "Unknown environment")
        self.should_output = os.getenv("SHOULD_OUTPUT", True)
        self.strategy_name = os.getenv("_STRATEGY", None)
        self.timeframe = os.getenv("_STRATEGY_TIMEFRAME", None)

    @classmethod
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def _get_instance(self):
        return f"{self.purpose}-{self.environment}"

    @classmethod
    def get_logger(
        cls,
        log_level: Literal["INFO", "DEBUG", "WARNING"] = None,
        handler_type: Literal["console", "file"] = "file",
        formatter: Literal["basic"] = "basic",
    ) -> logging.LoggerAdapter:
        """Get or create the singleton logger instance.

        Returns a preconfigured logger with the specified configuration.
        Subsequent calls return the same logger instance (singleton pattern).

        Args:
            log_level (Literal["INFO", "DEBUG", "WARNING"], optional): The logging level.
                Controls the verbosity of logged messages. Defaults to None (uses INFO).
            handler_type (Literal["console", "file"], optional): Output destination.
                "console" for stdout, "file" for log files. Defaults to "file".
            formatter (Literal["basic"], optional): Log message format style.
                Currently only "basic" format is supported. Defaults to "basic".

        Returns:
            logging.LoggerAdapter: The configured logger instance.

        Example:
            >>> logger = Logger.get_logger(log_level="DEBUG", handler_type="console")
            >>> logger.debug("Debug message")
            >>> logger.info("Info message")
        """
        if cls._instance is None:
            cls(log_level=log_level)  # Ensure instance is created  # noqa: E701

        if cls._logger_adapter is None:
            logger = logging.getLogger(cls._instance.purpose)
            logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

            if not logger.handlers:
                cls._instance._add_handler(logger, handler_type, formatter)  # noqa: E701

            cls._logger_adapter = logging.LoggerAdapter(logger, extra={})

        return cls._logger_adapter  # Ensure the same instance is always returned

    def _add_formatter(self, formater_type: Literal["basic"]) -> logging.Formatter:
        instance = self._get_instance()
        if formater_type == "basic":
            if self.strategy_name is not None:
                return logging.Formatter(f"%(asctime)s - %(name)s - %(levelname)s - {self.strategy_name} - {self.timeframe} - {instance} - %(message)s")
            else:
                return logging.Formatter(f"%(asctime)s - %(name)s - %(levelname)s - {instance} - %(message)s")

    def _add_handler(
        self,
        logger,
        handler_type: Literal["console", "file"],
        formatter_type: Literal["basic"] = "basic",
    ) -> None:
        """Add handler.

        There will be different handlers to loggers.

        Args:
        ----
            logger,
            handler_type: Literal["console", "file"],
            formater_type: Literal["basic"] = "basic",

        """

        instance = self._get_instance()

        if handler_type == "console":
            handler = logging.StreamHandler()  # noqa: E701
        elif handler_type == "file":
            handler = logging.FileHandler(f"{instance.replace('-', '_')}.log")  # noqa: E701
        else:
            return  # noqa: E701

        formatter = self._add_formatter(formatter_type)

        handler.setFormatter(formatter)
        logger.addHandler(handler)

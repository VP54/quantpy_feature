from pydantic import BaseModel

class Frequency(BaseModel):
    value: str = ...

    @staticmethod
    def from_string(value: str) -> "Frequency":
        mapping = {
            "1m": 1,
            "5m": 5,
            "15m": 15,
            "30m": 30,
            "1h": 60,
            "2h": 120,
            "4h": 240,
            "6h": 360,
            "8h": 480,
            "12h": 720,
            "24h": 1440,
            "1d": 1440,
        }

        if value in mapping:
            return Frequency(value=value)
        raise ValueError(f"Invalid frequency: {value}")

    @property
    def value(self) -> int:
        # You can also add a getter for the value attribute
        pass

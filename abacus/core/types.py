"""Core data types shared across the entire system."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class AssetClass(str, Enum):
    CRYPTO = "crypto"
    EQUITY = "equity"
    FOREX = "forex"
    OPTION = "option"


class Interval(str, Enum):
    TICK = "tick"
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"
    W1 = "1w"


class SignalType(str, Enum):
    LONG = "long"
    SHORT = "short"
    EXIT = "exit"


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True, slots=True)
class Bar:
    """OHLCV bar - the universal price data unit."""

    time: datetime
    symbol: str
    exchange: str
    asset_class: AssetClass
    interval: Interval
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float = 0.0
    trades_count: int = 0

    @property
    def mid(self) -> float:
        return (self.high + self.low) / 2

    @property
    def range(self) -> float:
        return self.high - self.low

    @property
    def body(self) -> float:
        return abs(self.close - self.open)

    @property
    def is_bullish(self) -> bool:
        return self.close >= self.open


@dataclass(frozen=True, slots=True)
class Tick:
    """Individual trade/tick data."""

    time: datetime
    symbol: str
    exchange: str
    price: float
    quantity: float
    side: Side
    trade_id: Optional[int] = None
    quote_quantity: float = 0.0


@dataclass(frozen=True, slots=True)
class OrderBookSnapshot:
    """Order book snapshot at a point in time."""

    time: datetime
    symbol: str
    exchange: str
    bids: tuple[tuple[float, float], ...]  # ((price, qty), ...)
    asks: tuple[tuple[float, float], ...]
    spread: float = 0.0


@dataclass(frozen=True, slots=True)
class FundingRate:
    """Perpetual futures funding rate."""

    time: datetime
    symbol: str
    exchange: str
    rate: float
    next_time: Optional[datetime] = None


@dataclass(slots=True)
class Signal:
    """Trading signal produced by a strategy."""

    time: datetime
    symbol: str
    signal_type: SignalType
    strength: float  # 0.0 to 1.0
    confidence: float  # 0.0 to 1.0
    strategy: str
    metadata: dict = field(default_factory=dict)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)

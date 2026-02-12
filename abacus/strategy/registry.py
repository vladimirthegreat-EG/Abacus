"""Strategy registry — central catalog of all available strategies.

Maps strategy names to their classes with metadata about which books
informed each one. This is the single source of truth for what
strategies the system knows about.
"""

from __future__ import annotations

from typing import Optional

from abacus.strategy.base import BaseStrategy
from abacus.strategy.rule_based.trend_following import (
    DualMomentumStrategy,
    KAMATrendStrategy,
)
from abacus.strategy.rule_based.mean_reversion import (
    BollingerReversionStrategy,
    RSIReversionStrategy,
)
from abacus.strategy.rule_based.volatility_breakout import (
    ChannelBreakoutStrategy,
    VolatilityBreakoutStrategy,
)
from abacus.strategy.rule_based.pivot_reversal import PivotPointStrategy
from abacus.strategy.rule_based.regime_filter import RegimeFilterStrategy
from abacus.strategy.rule_based.macd_divergence import MACDDivergenceStrategy
from abacus.strategy.rule_based.vwap_institutional import VWAPReversionStrategy


# Registry: name -> strategy class
STRATEGY_REGISTRY: dict[str, type[BaseStrategy]] = {
    "kama_trend": KAMATrendStrategy,
    "dual_momentum": DualMomentumStrategy,
    "bollinger_reversion": BollingerReversionStrategy,
    "rsi_reversion": RSIReversionStrategy,
    "volatility_breakout": VolatilityBreakoutStrategy,
    "channel_breakout": ChannelBreakoutStrategy,
    "pivot_reversal": PivotPointStrategy,
    "regime_filter": RegimeFilterStrategy,
    "macd_divergence": MACDDivergenceStrategy,
    "vwap_reversion": VWAPReversionStrategy,
}


def get_strategy(name: str, params: Optional[dict] = None) -> BaseStrategy:
    """Instantiate a strategy by name."""
    cls = STRATEGY_REGISTRY.get(name)
    if cls is None:
        available = ", ".join(sorted(STRATEGY_REGISTRY.keys()))
        raise ValueError(f"Unknown strategy: {name}. Available: {available}")
    return cls(params=params)


def list_strategies() -> list[dict]:
    """List all strategies with their metadata and book references."""
    result = []
    for name, cls in STRATEGY_REGISTRY.items():
        instance = cls()
        meta = instance.meta
        result.append({
            "name": name,
            "description": meta.description,
            "books": meta.books,
            "domains": meta.domains,
            "timeframes": meta.timeframes,
            "asset_classes": meta.asset_classes,
        })
    return result

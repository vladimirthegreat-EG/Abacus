"""Rule-based strategies — each derived from specific book knowledge."""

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

__all__ = [
    "KAMATrendStrategy",
    "DualMomentumStrategy",
    "BollingerReversionStrategy",
    "RSIReversionStrategy",
    "VolatilityBreakoutStrategy",
    "ChannelBreakoutStrategy",
    "PivotPointStrategy",
    "RegimeFilterStrategy",
    "MACDDivergenceStrategy",
    "VWAPReversionStrategy",
]

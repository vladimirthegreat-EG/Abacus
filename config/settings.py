"""Centralized settings using Pydantic with .env support."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_FILE = str(_PROJECT_ROOT / ".env")


class BinanceSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BINANCE_", env_file=_ENV_FILE, extra="ignore")

    api_key: str = ""
    api_secret: str = ""
    testnet: bool = True
    base_url: str = "https://fapi.binance.com"
    ws_url: str = "wss://fstream.binance.com/stream"
    max_requests_per_minute: int = 1200


class AlphaVantageSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ALPHAVANTAGE_", env_file=_ENV_FILE, extra="ignore")
    api_key: str = ""


class PolygonSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="POLYGON_", env_file=_ENV_FILE, extra="ignore")
    api_key: str = ""


class AlpacaSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ALPACA_", env_file=_ENV_FILE, extra="ignore")
    api_key: str = ""
    api_secret: str = ""
    paper: bool = True


class FinnhubSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FINNHUB_", env_file=_ENV_FILE, extra="ignore")
    api_key: str = ""
    base_url: str = "https://finnhub.io/api/v1"
    max_requests_per_minute: int = 60
    retry_max_attempts: int = 3
    retry_base_delay: float = 1.0


class MonitoringSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=_ENV_FILE, extra="ignore")
    discord_webhook: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""


class EGXSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EGX_", env_file=_ENV_FILE, extra="ignore")
    trading_days: list[str] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday"]
    market_open: str = "10:00"
    market_close: str = "14:15"
    timezone: str = "Africa/Cairo"
    eodhd_api_key: str = ""


class TradingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TRADING_", env_file=_ENV_FILE, extra="ignore")
    account_size: float = 100_000.0       # total account in USD/EGP
    max_risk_per_trade: float = 0.02      # 2% of account per trade
    max_portfolio_risk: float = 0.10      # 10% total open risk
    default_leverage: float = 1.0         # 1x = no leverage
    crypto_leverage: float = 2.0          # default leverage for crypto
    futures_leverage: float = 5.0         # default leverage for futures
    tp_ratios: list[float] = [1.5, 2.5, 4.0]  # TP1=1.5R, TP2=2.5R, TP3=4R
    trail_stop_atr_mult: float = 1.5      # trailing stop = 1.5x ATR
    partial_exit_pcts: list[float] = [0.33, 0.33, 0.34]  # scale-out at TP1/TP2/TP3
    currency: str = "USD"


class RetrainingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RETRAIN_", env_file=_ENV_FILE, extra="ignore")
    max_staleness_days: int = 30
    min_new_bars: int = 50
    drift_threshold: float = 0.1
    degradation_threshold: float = 0.05
    default_period: str = "5y"
    check_interval_hours: int = 24


class OptimizerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OPTIMIZER_", env_file=_ENV_FILE, extra="ignore")
    n_trials: int = 500                      # backtest sweep trials per symbol
    objective: str = "sharpe_dd"             # scoring: sharpe_dd | sharpe | return_dd
    max_leverage: float = 20.0               # absolute cap
    max_risk_per_trade: float = 0.10         # absolute cap (10%)
    equity_max_leverage: float = 4.0
    crypto_max_leverage: float = 20.0
    futures_max_leverage: float = 10.0
    egx_max_leverage: float = 3.0
    enabled: bool = True                     # use optimizer when available


class Settings(BaseSettings):
    """Top-level settings loaded from .env file at project root."""

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    duckdb_path: str = Field(default="data/abacus.duckdb", alias="DUCKDB_PATH")

    # Sub-settings (loaded via env prefix)
    binance: BinanceSettings = Field(default_factory=BinanceSettings)
    alphavantage: AlphaVantageSettings = Field(default_factory=AlphaVantageSettings)
    polygon: PolygonSettings = Field(default_factory=PolygonSettings)
    alpaca: AlpacaSettings = Field(default_factory=AlpacaSettings)
    finnhub: FinnhubSettings = Field(default_factory=FinnhubSettings)
    monitoring: MonitoringSettings = Field(default_factory=MonitoringSettings)
    egx: EGXSettings = Field(default_factory=EGXSettings)
    trading: TradingSettings = Field(default_factory=TradingSettings)
    retraining: RetrainingSettings = Field(default_factory=RetrainingSettings)
    optimizer: OptimizerSettings = Field(default_factory=OptimizerSettings)

    @property
    def db_path(self) -> Path:
        p = Path(self.duckdb_path)
        if not p.is_absolute():
            p = _PROJECT_ROOT / p
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


# Singleton
settings = Settings()

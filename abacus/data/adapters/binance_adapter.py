"""Binance Futures data adapter.

Refactored from the original strats/data_acquisition.py.
Supports both historical REST fetches and real-time WebSocket streaming.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Callable, Optional

import pandas as pd
import websocket

from abacus.core.types import AssetClass, Interval, Side, Tick
from abacus.data.adapters.base import DataAdapter

logger = logging.getLogger(__name__)

# Map our Interval enum to Binance kline interval strings
_INTERVAL_MAP = {
    Interval.M1: "1m",
    Interval.M5: "5m",
    Interval.M15: "15m",
    Interval.H1: "1h",
    Interval.H4: "4h",
    Interval.D1: "1d",
    Interval.W1: "1w",
}


class BinanceAdapter(DataAdapter):
    """Adapter for Binance Futures (USDT-M perpetuals)."""

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        testnet: bool = True,
    ) -> None:
        from binance.client import Client

        self._client = Client(api_key=api_key, api_secret=api_secret, testnet=testnet)
        self._ws: Optional[websocket.WebSocketApp] = None
        self._ws_thread: Optional[threading.Thread] = None
        self._running = False
        self._tick_buffer: deque[Tick] = deque(maxlen=10_000)

    @property
    def name(self) -> str:
        return "binance"

    @property
    def asset_class(self) -> AssetClass:
        return AssetClass.CRYPTO

    def normalize_symbol(self, symbol: str) -> str:
        # BTCUSDT -> BTC/USDT
        if symbol.endswith("USDT"):
            base = symbol[: -4]
            return f"{base}/USDT"
        return symbol

    def get_supported_intervals(self) -> list[Interval]:
        return list(_INTERVAL_MAP.keys())

    # ── Historical data ─────────────────────────────────────

    def fetch_historical(
        self,
        symbol: str,
        interval: Interval,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        """Fetch historical klines from Binance Futures REST API."""
        binance_interval = _INTERVAL_MAP.get(interval)
        if binance_interval is None:
            raise ValueError(f"Unsupported interval for Binance: {interval}")

        # Binance expects symbol without slash: BTC/USDT -> BTCUSDT
        raw_symbol = symbol.replace("/", "")

        kwargs: dict = {
            "symbol": raw_symbol,
            "interval": binance_interval,
            "limit": min(limit, 1500),
        }
        if start:
            kwargs["startTime"] = int(start.timestamp() * 1000)
        if end:
            kwargs["endTime"] = int(end.timestamp() * 1000)

        try:
            klines = self._client.futures_klines(**kwargs)
        except Exception:
            logger.exception("Error fetching Binance klines for %s", symbol)
            return pd.DataFrame()

        if not klines:
            return pd.DataFrame()

        records = []
        for k in klines:
            records.append({
                "time": datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
                "quote_volume": float(k[7]),
                "trades_count": int(k[8]),
            })

        return self._make_df(records, symbol, interval)

    # ── Live streaming ──────────────────────────────────────

    def stream_live(self, symbols: list[str], callback: Callable) -> None:
        """Start WebSocket streams for trade data on given symbols.

        callback receives Tick objects.
        """
        if self._running:
            logger.warning("WebSocket already running")
            return

        self._running = True
        streams = []
        for sym in symbols:
            raw = sym.replace("/", "").lower()
            streams.append(f"{raw}@trade")

        ws_url = "wss://fstream.binance.com/stream?streams=" + "/".join(streams)

        def on_message(ws, message):
            try:
                data = json.loads(message)
                msg = data.get("data", {})
                if msg.get("e") == "trade":
                    tick = Tick(
                        time=datetime.fromtimestamp(msg["T"] / 1000, tz=timezone.utc),
                        symbol=self.normalize_symbol(msg["s"]),
                        exchange=self.name,
                        price=float(msg["p"]),
                        quantity=float(msg["q"]),
                        side=Side.SELL if msg["m"] else Side.BUY,
                        trade_id=msg["t"],
                        quote_quantity=float(msg["p"]) * float(msg["q"]),
                    )
                    self._tick_buffer.append(tick)
                    callback(tick)
            except Exception:
                logger.exception("Error processing WebSocket message")

        def on_error(ws, error):
            logger.error("WebSocket error: %s", error)

        def on_close(ws, code, msg):
            logger.info("WebSocket closed (code=%s)", code)

        self._ws = websocket.WebSocketApp(
            ws_url,
            on_message=on_message,
            on_error=on_error,
            on_close=on_close,
        )
        self._ws_thread = threading.Thread(target=self._ws.run_forever, daemon=True)
        self._ws_thread.start()
        logger.info("Started Binance WebSocket for %d symbols", len(symbols))

    def stop_stream(self) -> None:
        self._running = False
        if self._ws:
            self._ws.close()

    # ── Convenience methods ─────────────────────────────────

    def get_exchange_info(self, symbol: str) -> dict:
        """Get trading rules for a symbol (min qty, tick size, etc.)."""
        raw = symbol.replace("/", "")
        try:
            info = self._client.futures_exchange_info()
            for s in info.get("symbols", []):
                if s["symbol"] == raw:
                    return s
        except Exception:
            logger.exception("Error fetching exchange info")
        return {}

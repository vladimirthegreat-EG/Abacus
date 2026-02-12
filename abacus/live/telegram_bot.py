"""Telegram bot — pushes trading signals and daily summaries.

Setup:
  1. Create bot via @BotFather → get token
  2. Add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to .env
  3. Start receiving signals!

Usage:
    notifier = TelegramNotifier(bot_token, chat_id)
    notifier.send_signal(signal)
    notifier.send_daily_summary(signals)
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)


class TelegramNotifier:
    """Sends trading signals and reports via Telegram."""

    def __init__(self, bot_token: str, chat_id: str) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id

    def _run_async(self, coro):
        """Run an async coroutine synchronously."""
        try:
            loop = asyncio.get_running_loop()
            # Already in an event loop — schedule as task
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(asyncio.run, coro).result()
        except RuntimeError:
            return asyncio.run(coro)

    async def _send_message(self, text: str, parse_mode: str = "HTML") -> bool:
        """Send a message via Telegram Bot API."""
        from telegram import Bot

        try:
            bot = Bot(token=self.bot_token)
            await bot.send_message(
                chat_id=self.chat_id,
                text=text,
                parse_mode=parse_mode,
            )
            return True
        except Exception as e:
            logger.error("Telegram send failed: %s", e)
            return False

    def send_signal(self, signal) -> bool:
        """Send a single trading signal notification with full trade plan."""
        emoji = "\U0001f7e2" if signal.direction == "long" else "\U0001f534"
        direction = signal.direction.upper()

        # Determine market
        market = "EGX" if ".CA" in signal.symbol else "Crypto" if "-USD" in signal.symbol else "US"

        text = f"{emoji} <b>{direction} {signal.symbol}</b> ({market})\n"
        text += f"ML Probability: {signal.ml_probability:.0%} | Regime: {signal.regime}\n"
        text += "\n"

        # Entry
        text += f"\U0001f3af <b>Entry Plan</b>\n"
        text += f"  Entry: {signal.entry_price:.2f}\n"
        if signal.entry_zone_low and signal.entry_zone_high:
            text += f"  Limit Zone: {signal.entry_zone_low:.2f} — {signal.entry_zone_high:.2f}\n"
        text += "\n"

        # Stop loss
        text += f"\U0001f6d1 <b>Stop Loss</b>\n"
        text += f"  Stop: {signal.stop_price:.2f} ({signal.stop_pct:.1f}% risk)\n"
        if signal.trail_stop_price > 0:
            text += f"  Trail Stop: {signal.trail_stop_price:.2f} (ATR x{signal.trail_stop_atr:.2f})\n"
        text += "\n"

        # Take profits
        text += f"\U0001f4b0 <b>Take Profits</b>\n"
        if signal.tp1_price > 0:
            text += f"  TP1: {signal.tp1_price:.2f}  (R:R {signal.risk_reward_tp1:.1f}x) — exit {signal.partial_exit_pcts[0]:.0%}\n"
        if signal.tp2_price > 0:
            text += f"  TP2: {signal.tp2_price:.2f}  (R:R {signal.risk_reward_tp2:.1f}x) — exit {signal.partial_exit_pcts[1]:.0%}\n"
        if signal.tp3_price > 0:
            text += f"  TP3: {signal.tp3_price:.2f}  (R:R {signal.risk_reward_tp3:.1f}x) — exit {signal.partial_exit_pcts[2]:.0%}\n"
        text += "\n"

        # Position sizing
        text += f"\U0001f4ca <b>Position Sizing</b>\n"
        text += f"  Size: {signal.position_size_shares:.0f} shares\n"
        text += f"  Value: ${signal.position_value:,.0f}\n"
        text += f"  Risk: ${signal.dollar_risk:,.0f} ({signal.risk_pct_of_account:.1f}% of account)\n"
        if signal.leverage > 1.0:
            text += f"  Leverage: {signal.leverage:.1f}x → Exposure: ${signal.effective_exposure:,.0f}\n"
        text += "\n"

        # Context
        text += f"\U0001f4c8 ATR: {signal.atr:.2f} ({signal.atr_pct:.1f}%)"
        if signal.volume_ratio > 0:
            text += f" | Vol: {signal.volume_ratio:.1f}x avg"
        text += "\n"

        if signal.contributing_strategies:
            strats = ", ".join(signal.contributing_strategies[:4])
            text += f"Strategies: {strats}\n"

        if signal.model_version:
            text += f"Model: {signal.model_version}\n"

        return self._run_async(self._send_message(text))

    def send_daily_summary(self, signals: list, portfolio_status: Optional[dict] = None) -> bool:
        """Send daily summary of all signals."""
        if not signals:
            text = f"\U0001f4ca <b>Daily Signal Summary</b> \u2014 {datetime.now():%b %d, %Y}\n\nNo signals today."
            return self._run_async(self._send_message(text))

        text = f"\U0001f4ca <b>Daily Signal Summary</b> \u2014 {datetime.now():%b %d, %Y}\n\n"

        # Group by market
        by_market: dict[str, list] = {}
        for sig in signals:
            if ".CA" in sig.symbol:
                market = "EGX"
            elif "-USD" in sig.symbol:
                market = "Crypto"
            elif sig.symbol in ("GC=F", "XAUUSD=X"):
                market = "Commodities"
            else:
                market = "US"

            by_market.setdefault(market, []).append(sig)

        for market, sigs in by_market.items():
            text += f"<b>{market}</b> ({len(sigs)} signals):\n"
            for sig in sigs:
                emoji = "\U0001f7e2" if sig.direction == "long" else "\U0001f534"
                text += (
                    f"  {emoji} {sig.symbol} {sig.direction.upper()} "
                    f"P={sig.ml_probability:.0%}\n"
                    f"     Entry: {sig.entry_price:.2f} | Stop: {sig.stop_price:.2f}\n"
                    f"     TP: {sig.tp1_price:.2f} / {sig.tp2_price:.2f} / {sig.tp3_price:.2f}\n"
                    f"     Size: {sig.position_size_shares:.0f} | Risk: ${sig.dollar_risk:,.0f}"
                )
                if sig.leverage > 1.0:
                    text += f" | Lev: {sig.leverage:.0f}x"
                text += "\n"
            text += "\n"

        # Total risk
        total_risk = sum(s.dollar_risk for s in signals)
        total_value = sum(s.position_value for s in signals)
        text += f"<b>Total:</b> {len(signals)} signals | Value: ${total_value:,.0f} | Risk: ${total_risk:,.0f}\n"

        if portfolio_status:
            daily = portfolio_status.get("daily_pnl", 0)
            mtd = portfolio_status.get("mtd_pnl", 0)
            text += f"Portfolio: {daily:+.1f}% today | {mtd:+.1f}% MTD\n"

        return self._run_async(self._send_message(text))

    def send_retrain_report(self, results: dict) -> bool:
        """Send retraining results notification."""
        text = f"\U0001f504 <b>Model Retrain Report</b> \u2014 {datetime.now():%b %d, %Y}\n\n"

        trained = {k: v for k, v in results.items() if v.get("status") == "ok"}
        skipped = {k: v for k, v in results.items() if v.get("status") == "skipped"}
        failed = {k: v for k, v in results.items() if v.get("status") in ("failed", "error")}

        if trained:
            text += f"<b>Trained ({len(trained)}):</b>\n"
            for sym, r in trained.items():
                promoted = "\u2705" if r.get("promoted") else "\u23f3"
                f1 = r.get("metrics", {}).get("f1", 0)
                text += f"  {promoted} {sym}: F1={f1:.3f} v={r.get('version_id', '?')}\n"
            text += "\n"

        if skipped:
            text += f"Skipped: {len(skipped)} (up to date)\n"
        if failed:
            text += f"\u274c Failed: {', '.join(failed.keys())}\n"

        return self._run_async(self._send_message(text))

    def send_alert(self, message: str) -> bool:
        """Send a generic alert message."""
        text = f"\u26a0\ufe0f <b>Alert</b>\n{message}"
        return self._run_async(self._send_message(text))

    def test_connection(self) -> bool:
        """Test bot connectivity."""
        return self._run_async(
            self._send_message("\u2705 Abacus Engine connected! Ready to send signals.")
        )

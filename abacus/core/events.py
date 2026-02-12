"""Simple event bus for loose coupling between components.

Works identically in live mode (real-time events) and backtest mode
(events replayed from historical data).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Type alias for event handlers
Handler = Callable[..., Any]


class EventBus:
    """Publish/subscribe event bus.

    Usage:
        bus = EventBus()
        bus.subscribe("tick", my_handler)
        bus.publish("tick", tick_data)
    """

    def __init__(self) -> None:
        self._handlers: dict[str, list[Handler]] = defaultdict(list)

    def subscribe(self, event_type: str, handler: Handler) -> None:
        self._handlers[event_type].append(handler)

    def unsubscribe(self, event_type: str, handler: Handler) -> None:
        try:
            self._handlers[event_type].remove(handler)
        except ValueError:
            pass

    def publish(self, event_type: str, *args: Any, **kwargs: Any) -> None:
        for handler in self._handlers.get(event_type, []):
            try:
                handler(*args, **kwargs)
            except Exception:
                logger.exception("Error in handler %s for event %s", handler.__name__, event_type)

    def clear(self) -> None:
        self._handlers.clear()

"""Historical crisis catalog — 15 major market dislocations (1987-2025).

Each event defines the crisis start date, peak severity date, and approximate
recovery date. These anchor the phased fingerprint extraction (shock/panic/stabilization).

Phase durations:
  - Shock:          Days 0-5   (initial dislocation)
  - Panic:          Days 5-20  (contagion, margin calls, forced selling)
  - Stabilization:  Days 20-60 (bottoming, policy response, recovery attempts)

Events are defined by start date (first notable selloff) not the "official"
date often cited in hindsight. The start date is where the fingerprint
extraction begins.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True, slots=True)
class CrisisEvent:
    """A historical market crisis episode."""

    name: str
    start: date           # first notable selloff day
    peak_severity: date   # worst single day or trough
    recovery: date        # approximate return to pre-crisis levels
    description: str
    category: str         # "crash", "correction", "flash", "systemic", "external"
    max_drawdown_pct: float   # approximate peak-to-trough %
    vix_peak: float           # approximate VIX high (0 if unavailable)


# ── 15 Historical Crisis Events ──────────────────────────────────

CRISIS_CATALOG: dict[str, CrisisEvent] = {
    "black_monday_1987": CrisisEvent(
        name="Black Monday",
        start=date(1987, 10, 14),
        peak_severity=date(1987, 10, 19),
        recovery=date(1989, 7, 1),
        description="S&P dropped 20.5% in a single day. Portfolio insurance cascade.",
        category="crash",
        max_drawdown_pct=-33.5,
        vix_peak=150.0,  # estimated, VIX didn't exist yet
    ),
    "ltcm_1998": CrisisEvent(
        name="LTCM / Russian Default",
        start=date(1998, 8, 4),
        peak_severity=date(1998, 10, 8),
        recovery=date(1998, 11, 24),
        description="Russian sovereign default + LTCM leverage unwind. Fed-orchestrated bailout.",
        category="systemic",
        max_drawdown_pct=-19.3,
        vix_peak=45.7,
    ),
    "dotcom_2000": CrisisEvent(
        name="Dot-com Crash",
        start=date(2000, 3, 10),
        peak_severity=date(2002, 10, 9),
        recovery=date(2007, 5, 30),
        description="Tech bubble burst. NASDAQ lost 78%. Multi-year bear market.",
        category="crash",
        max_drawdown_pct=-49.1,
        vix_peak=43.7,
    ),
    "sept_11_2001": CrisisEvent(
        name="September 11 Attacks",
        start=date(2001, 9, 10),
        peak_severity=date(2001, 9, 21),
        recovery=date(2001, 11, 26),
        description="Terrorist attacks closed NYSE for 4 days. Sharp selloff on reopen.",
        category="external",
        max_drawdown_pct=-11.6,
        vix_peak=43.7,
    ),
    "gfc_2008": CrisisEvent(
        name="Global Financial Crisis",
        start=date(2008, 9, 15),
        peak_severity=date(2009, 3, 9),
        recovery=date(2013, 3, 28),
        description="Lehman bankruptcy. Credit freeze. Housing collapse. SPY fell 57%.",
        category="systemic",
        max_drawdown_pct=-56.8,
        vix_peak=80.9,
    ),
    "flash_crash_2010": CrisisEvent(
        name="Flash Crash",
        start=date(2010, 5, 6),
        peak_severity=date(2010, 5, 6),
        recovery=date(2010, 5, 27),
        description="Dow dropped 1000 points in minutes. HFT cascade.",
        category="flash",
        max_drawdown_pct=-9.2,
        vix_peak=40.1,
    ),
    "euro_debt_2011": CrisisEvent(
        name="European Debt Crisis",
        start=date(2011, 7, 22),
        peak_severity=date(2011, 10, 3),
        recovery=date(2012, 3, 15),
        description="Greek/Italian sovereign debt fears. US downgrade by S&P.",
        category="systemic",
        max_drawdown_pct=-19.4,
        vix_peak=48.0,
    ),
    "china_deval_2015": CrisisEvent(
        name="China Devaluation / Yuan Shock",
        start=date(2015, 8, 18),
        peak_severity=date(2015, 8, 25),
        recovery=date(2015, 11, 3),
        description="PBoC surprised with yuan devaluation. Global contagion fears.",
        category="external",
        max_drawdown_pct=-12.4,
        vix_peak=53.3,
    ),
    "volmageddon_2018": CrisisEvent(
        name="Volmageddon",
        start=date(2018, 2, 2),
        peak_severity=date(2018, 2, 8),
        recovery=date(2018, 8, 24),
        description="XIV/SVXY implosion. Short-vol unwind. VIX spiked from 13 to 50.",
        category="flash",
        max_drawdown_pct=-10.2,
        vix_peak=50.3,
    ),
    "covid_2020": CrisisEvent(
        name="COVID-19 Crash",
        start=date(2020, 2, 19),
        peak_severity=date(2020, 3, 23),
        recovery=date(2020, 8, 18),
        description="Pandemic panic. Fastest bear market in history. Fed unlimited QE.",
        category="crash",
        max_drawdown_pct=-33.9,
        vix_peak=82.7,
    ),
    "meme_squeeze_2021": CrisisEvent(
        name="Meme Stock Squeeze",
        start=date(2021, 1, 25),
        peak_severity=date(2021, 1, 28),
        recovery=date(2021, 2, 16),
        description="GME/AMC short squeeze. Broker restrictions. Market-wide deleveraging.",
        category="flash",
        max_drawdown_pct=-4.1,
        vix_peak=37.2,
    ),
    "crypto_winter_2022": CrisisEvent(
        name="Crypto Winter / Tech Selloff",
        start=date(2022, 1, 3),
        peak_severity=date(2022, 10, 12),
        recovery=date(2024, 1, 19),
        description="Fed rate hikes. NASDAQ fell 33%. Luna/FTX collapse in crypto.",
        category="crash",
        max_drawdown_pct=-25.4,
        vix_peak=36.5,
    ),
    "svb_2023": CrisisEvent(
        name="SVB / Regional Banking Crisis",
        start=date(2023, 3, 8),
        peak_severity=date(2023, 3, 13),
        recovery=date(2023, 6, 2),
        description="Silicon Valley Bank run. Contagion to Signature, First Republic.",
        category="systemic",
        max_drawdown_pct=-7.6,
        vix_peak=26.5,
    ),
    "yen_carry_2024": CrisisEvent(
        name="Yen Carry Trade Unwind",
        start=date(2024, 7, 31),
        peak_severity=date(2024, 8, 5),
        recovery=date(2024, 8, 22),
        description="BoJ rate hike triggered massive yen carry trade unwind. Nikkei -12% in a day.",
        category="systemic",
        max_drawdown_pct=-8.5,
        vix_peak=65.7,
    ),
    "tariff_shock_2025": CrisisEvent(
        name="Tariff Shock",
        start=date(2025, 4, 2),
        peak_severity=date(2025, 4, 8),
        recovery=date(2025, 5, 15),
        description="Reciprocal tariff announcements. Global trade war fears.",
        category="external",
        max_drawdown_pct=-12.1,
        vix_peak=52.3,
    ),
}


def get_crisis_events_in_range(start: date, end: date) -> list[CrisisEvent]:
    """Return crisis events whose shock phase falls within a date range."""
    return [
        event for event in CRISIS_CATALOG.values()
        if start <= event.start <= end
    ]

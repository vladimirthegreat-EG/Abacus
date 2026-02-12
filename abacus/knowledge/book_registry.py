"""Registry mapping each book to its domains, key topics, and file path."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BOOKS_DIR = Path(r"C:\Users\V\Desktop\The abacus journalis\Books")

# Reference docs from the skills library
SKILLS_REFS_DIR = Path(r"C:\Users\V\.claude\skills\trading-analysis\references")


@dataclass
class BookInfo:
    id: str
    title: str
    author: str
    year: int
    filename: str
    domains: list[str]
    key_topics: list[str] = field(default_factory=list)

    @property
    def path(self) -> Path:
        return BOOKS_DIR / self.filename


BOOK_REGISTRY: dict[str, BookInfo] = {
    "de_prado_2018": BookInfo(
        id="de_prado_2018",
        title="Advances in Financial Machine Learning",
        author="Marcos Lopez de Prado",
        year=2018,
        filename="Marcos Lopez de Prado - Advances in Financial Machine Learning-Wiley (2018) (1).pdf",
        domains=["ml", "features", "backtesting", "microstructure"],
        key_topics=[
            "triple barrier labeling", "meta-labeling", "fractional differentiation",
            "purged cross-validation", "feature importance", "bet sizing",
            "structural breaks", "entropy features", "microstructural features",
            "tick bars", "volume bars", "dollar bars",
        ],
    ),
    "kaufman_1998": BookInfo(
        id="kaufman_1998",
        title="Trading Systems and Methods",
        author="Perry J. Kaufman",
        year=1998,
        filename="(Wiley trading advantage) Perry J. Kaufman - Trading Systems and Methods-Wiley (1998) (1).pdf",
        domains=["systematic_trading", "indicators", "trend_following"],
        key_topics=[
            "moving averages", "trend following", "momentum", "pattern recognition",
            "regression", "cycle analysis", "risk control", "system testing",
        ],
    ),
    "vince_2009": BookInfo(
        id="vince_2009",
        title="The Leverage Space Trading Model",
        author="Ralph Vince",
        year=2009,
        filename="(Wiley Trading) Ralph Vince - The Leverage Space Trading Model_ Reconciling Portfolio Management Strategies and Economic Theory-Wiley (2009) (1).pdf",
        domains=["position_sizing", "risk", "portfolio"],
        key_topics=[
            "optimal f", "leverage space", "drawdown probability",
            "geometric growth", "kelly criterion", "HPR", "TWR",
        ],
    ),
    "mandelbrot_2006": BookInfo(
        id="mandelbrot_2006",
        title="The Misbehavior of Markets",
        author="Benoit Mandelbrot, Richard L. Hudson",
        year=2006,
        filename="Benoit Mandelbrot, Richard L. Hudson - The Misbehavior of Markets_ A Fractal View of Financial Turbulence-Basic Books (2006) (1).pdf",
        domains=["fractals", "risk", "market_theory"],
        key_topics=[
            "fat tails", "volatility clustering", "long memory",
            "multifractal model", "scaling laws", "market turbulence",
        ],
    ),
    "mandelbrot_1997": BookInfo(
        id="mandelbrot_1997",
        title="Fractals and Scaling in Finance",
        author="Benoit B. Mandelbrot",
        year=1997,
        filename="Benoit B. Mandelbrot (auth.) - Fractals and Scaling in Finance_ Discontinuity, Concentration, Risk. Selecta Volume E-Springer-Verlag New York (1997) (1).pdf",
        domains=["fractals", "fat_tails", "volatility_modeling"],
        key_topics=[
            "self-similarity", "Hurst exponent", "Levy stable distributions",
            "price discontinuity", "concentration", "scaling",
        ],
    ),
    "person_2013": BookInfo(
        id="person_2013",
        title="Mastering the Stock Market",
        author="John L. Person",
        year=2013,
        filename="John L. Person - Mastering the Stock Market_ High Probability Market Timing and Stock Selection Tools-John Wiley & Sons, Inc. (2013) (1).pdf",
        domains=["market_timing", "stock_selection", "technical_analysis"],
        key_topics=[
            "pivot points", "candlestick patterns", "market timing",
            "stock selection", "volume analysis", "trend identification",
        ],
    ),
    "mcdonald_2013": BookInfo(
        id="mcdonald_2013",
        title="Derivatives Markets (3rd Edition)",
        author="Robert L. McDonald",
        year=2013,
        filename="(Pearson series in finance) Robert L. McDonald - Derivatives markets-Pearson (2013) (1).pdf",
        domains=["derivatives", "options", "futures", "hedging"],
        key_topics=[
            "options pricing", "Black-Scholes", "Greeks", "futures",
            "forwards", "swaps", "hedging strategies",
        ],
    ),
    "mcdonald_2006": BookInfo(
        id="mcdonald_2006",
        title="Derivatives Markets (2nd Edition)",
        author="Robert L. McDonald",
        year=2006,
        filename="(The Addison-Wesley series in finance) Robert L. McDonald - Derivatives Markets-Addison-Wesley (2006).pdf",
        domains=["derivatives", "options", "futures"],
        key_topics=[
            "options pricing", "Black-Scholes", "binomial model",
            "forwards", "futures", "risk management",
        ],
    ),
    "roman_vol1_2017": BookInfo(
        id="roman_vol1_2017",
        title="Analytical Finance Volume I",
        author="Jan R. M. Roman",
        year=2017,
        filename="Jan R. M. Röman (auth.) - Analytical Finance_ Volume I_ The Mathematics of Equity Derivatives, Markets, Risk and Valuation-Palgrave Macmillan (2017) (1).pdf",
        domains=["equity_derivatives", "pricing", "stochastic_calculus"],
        key_topics=[
            "equity derivatives", "stochastic processes", "Ito calculus",
            "option pricing", "volatility surfaces",
        ],
    ),
    "roman_vol2_2017": BookInfo(
        id="roman_vol2_2017",
        title="Analytical Finance Volume II",
        author="Jan R. M. Roman",
        year=2017,
        filename="Jan R. M. Röman (auth.) -  Analytical Finance_ Volume II_ The Mathematics of Interest Rate Derivatives, Markets, Risk and Valuation-Palgrave Macmillan (2017) (1).pdf",
        domains=["interest_rate_derivatives", "fixed_income"],
        key_topics=[
            "interest rate models", "yield curves", "bond pricing",
            "swaps", "caps", "floors", "swaptions",
        ],
    ),
    "bodie_2003": BookInfo(
        id="bodie_2003",
        title="Essentials of Investments",
        author="Zvi Bodie, Alex Kane, Alan J. Marcus",
        year=2003,
        filename="Zvi Bodie, Alex Kane, Alan J. Marcus, Alan Marcus - Essentials of Investments-McGraw-Hill_Irwin (2003) (2).pdf",
        domains=["fundamentals", "portfolio_theory", "CAPM", "asset_allocation"],
        key_topics=[
            "CAPM", "efficient frontier", "portfolio theory", "asset allocation",
            "bond valuation", "mutual funds", "risk and return",
        ],
    ),
    "chiarella_2016": BookInfo(
        id="chiarella_2016",
        title="Sustainable Asset Accumulation and Dynamic Portfolio Decisions",
        author="Carl Chiarella, Willi Semmler, Chih-Ying Hsiao, Lebogang Mateane",
        year=2016,
        filename="(Dynamic Modeling and Econometrics in Economics and Finance 18) Carl Chiarella, Willi Semmler, Chih-Ying Hsiao, Lebogang Mateane (auth.) - Sustainable Asset Accumulation and Dynamic Portfolio Decision (1).pdf",
        domains=["dynamic_portfolio", "optimization", "accumulation"],
        key_topics=[
            "dynamic programming", "asset accumulation", "optimal control",
            "consumption-investment", "stochastic optimization",
        ],
    ),
    "everitt_2011": BookInfo(
        id="everitt_2011",
        title="An Introduction to Applied Multivariate Analysis with R",
        author="Brian Everitt, Torsten Hothorn",
        year=2011,
        filename="(Use R) Brian Everitt, Torsten Hothorn (auth.) - An Introduction to Applied Multivariate Analysis with R-Springer-Verlag New York (2011).pdf",
        domains=["pca", "clustering", "factor_analysis", "statistics"],
        key_topics=[
            "PCA", "factor analysis", "cluster analysis", "MDS",
            "discriminant analysis", "multivariate normal", "R",
        ],
    ),
}


# Reference markdown files from the skills library — also get indexed
SKILL_REFERENCES: list[dict] = [
    {
        "id": "skill_technical_analysis",
        "title": "Technical Analysis Reference",
        "path": SKILLS_REFS_DIR / "technical-analysis.md",
        "domains": ["technical_analysis", "indicators"],
    },
    {
        "id": "skill_risk_management",
        "title": "Risk Management Reference",
        "path": SKILLS_REFS_DIR / "risk-management.md",
        "domains": ["risk", "position_sizing"],
    },
    {
        "id": "skill_leverage_space",
        "title": "Leverage Space Reference",
        "path": SKILLS_REFS_DIR / "leverage-space.md",
        "domains": ["position_sizing", "optimal_f"],
    },
    {
        "id": "skill_multivariate_methods",
        "title": "Multivariate Methods Reference",
        "path": SKILLS_REFS_DIR / "multivariate-methods.md",
        "domains": ["pca", "clustering", "statistics"],
    },
    {
        "id": "skill_candlestick_patterns",
        "title": "Candlestick Patterns Reference",
        "path": SKILLS_REFS_DIR / "candlestick-patterns.md",
        "domains": ["technical_analysis", "patterns"],
    },
    {
        "id": "skill_options_strategies",
        "title": "Options Strategies Reference",
        "path": SKILLS_REFS_DIR / "options-strategies.md",
        "domains": ["options", "derivatives"],
    },
]


def get_books_by_domain(domain: str) -> list[BookInfo]:
    """Return all books that cover a given domain."""
    return [b for b in BOOK_REGISTRY.values() if domain in b.domains]


def get_all_domains() -> set[str]:
    """Return all unique domains across all books."""
    domains: set[str] = set()
    for book in BOOK_REGISTRY.values():
        domains.update(book.domains)
    return domains

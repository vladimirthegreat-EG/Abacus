"""Abacus Engine CLI — entry point for all commands."""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

# Ensure project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

app = typer.Typer(name="abacus", help="Abacus Engine - Algorithmic Trading Pipeline")
console = Console()

# ── Data commands ───────────────────────────────────────────


data_app = typer.Typer(help="Data ingestion and management")
app.add_typer(data_app, name="data")


@data_app.command("backfill")
def data_backfill(
    symbols: str = typer.Option("BTC/USDT", help="Comma-separated symbols"),
    adapter: str = typer.Option("binance", help="Data adapter: binance, yahoo"),
    interval: str = typer.Option("1d", help="Bar interval: 1m, 5m, 1h, 1d"),
    start: str = typer.Option("2024-01-01", help="Start date YYYY-MM-DD"),
    end: Optional[str] = typer.Option(None, help="End date YYYY-MM-DD (default: now)"),
):
    """Backfill historical data for given symbols."""
    from abacus.core.types import Interval
    from abacus.data.ingestion import Ingester
    from abacus.data.store import DataStore
    from config.settings import settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    interval_map = {i.value: i for i in Interval if i != Interval.TICK}
    iv = interval_map.get(interval)
    if iv is None:
        console.print(f"[red]Invalid interval: {interval}[/red]")
        raise typer.Exit(1)

    start_dt = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt = (
        datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc) if end else None
    )

    store = DataStore(settings.db_path)
    ingester = Ingester(store)

    # Register requested adapter
    if adapter == "binance":
        from abacus.data.adapters.binance_adapter import BinanceAdapter

        ingester.register_adapter(
            BinanceAdapter(
                api_key=settings.binance.api_key,
                api_secret=settings.binance.api_secret,
                testnet=settings.binance.testnet,
            )
        )
    elif adapter == "yahoo":
        from abacus.data.adapters.yahoo_adapter import YahooAdapter

        ingester.register_adapter(YahooAdapter())
    else:
        console.print(f"[red]Unknown adapter: {adapter}[/red]")
        raise typer.Exit(1)

    sym_list = [{"symbol": s.strip(), "adapter": adapter} for s in symbols.split(",")]

    console.print(f"\n[bold]Backfilling {len(sym_list)} symbols ({interval})...[/bold]\n")
    results = ingester.backfill_multiple(sym_list, iv, start_dt, end_dt)

    table = Table(title="Backfill Results")
    table.add_column("Symbol")
    table.add_column("Bars", justify="right")
    for sym, count in results.items():
        table.add_row(sym, str(count))
    table.add_row("[bold]Total[/bold]", f"[bold]{sum(results.values())}[/bold]")
    console.print(table)
    console.print(f"\nDatabase: {settings.db_path}")

    store.close()


@data_app.command("query")
def data_query(
    symbol: str = typer.Argument(help="Symbol to query"),
    adapter: str = typer.Option("binance", help="Exchange/adapter"),
    interval: str = typer.Option("1d", help="Bar interval"),
    limit: int = typer.Option(20, help="Number of rows"),
):
    """Query stored OHLCV data."""
    from abacus.data.store import DataStore
    from config.settings import settings

    store = DataStore(settings.db_path)
    df = store.get_bars(symbol, adapter, interval, limit=limit)

    if df.empty:
        console.print(f"[yellow]No data found for {symbol} on {adapter} ({interval})[/yellow]")
    else:
        console.print(f"\n[bold]{symbol}[/bold] on {adapter} ({interval}) — {len(df)} bars\n")
        # Show last N rows
        display_cols = ["time", "open", "high", "low", "close", "volume"]
        available = [c for c in display_cols if c in df.columns]
        console.print(df[available].tail(limit).to_string(index=False))

    store.close()


@data_app.command("list")
def data_list():
    """List all symbols in the database."""
    from abacus.data.store import DataStore
    from config.settings import settings

    store = DataStore(settings.db_path)
    symbols = store.get_symbols()

    if not symbols:
        console.print("[yellow]No data in database yet. Run 'abacus data backfill' first.[/yellow]")
    else:
        console.print(f"\n[bold]{len(symbols)} symbols in database:[/bold]")
        for s in symbols:
            console.print(f"  {s}")

    store.close()


# ── Knowledge commands ──────────────────────────────────────


knowledge_app = typer.Typer(help="Book knowledge base and RAG")
app.add_typer(knowledge_app, name="knowledge")


@knowledge_app.command("ingest")
def knowledge_ingest(
    book: Optional[str] = typer.Option(None, help="Specific book_id to ingest"),
    skills_only: bool = typer.Option(False, "--skills-only", help="Only ingest skill references"),
):
    """Ingest books and references into the vector store."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from abacus.knowledge.book_registry import BOOK_REGISTRY, SKILL_REFERENCES
    from abacus.knowledge.chunker import chunk_book, chunk_markdown
    from abacus.knowledge.embeddings import EmbeddingEngine
    from abacus.knowledge.pdf_extractor import extract_pdf
    from abacus.knowledge.vector_store import VectorStore

    embedder = EmbeddingEngine()
    store = VectorStore()
    total = 0

    if skills_only:
        for ref in SKILL_REFERENCES:
            path = Path(ref["path"])
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
            chunks = chunk_markdown(text, ref["id"], ref["title"], ref["domains"])
            if chunks:
                embs = embedder.embed([c.text for c in chunks]).tolist()
                total += store.add_chunks(chunks, embs)
    elif book:
        b = BOOK_REGISTRY.get(book)
        if not b or not b.path.exists():
            console.print(f"[red]Book not found: {book}[/red]")
            raise typer.Exit(1)
        extracted = extract_pdf(b.path, b.id, b.title, b.author)
        chunks = chunk_book(extracted, domains=b.domains)
        if chunks:
            embs = embedder.embed([c.text for c in chunks]).tolist()
            total = store.add_chunks(chunks, embs)
    else:
        console.print("[bold]Ingesting all books + skill references...[/bold]\n")
        for bid, b in BOOK_REGISTRY.items():
            if not b.path.exists():
                console.print(f"  [yellow]SKIP[/yellow] {bid}: file not found")
                continue
            try:
                extracted = extract_pdf(b.path, b.id, b.title, b.author)
                chunks = chunk_book(extracted, domains=b.domains)
                if chunks:
                    embs = embedder.embed([c.text for c in chunks]).tolist()
                    count = store.add_chunks(chunks, embs)
                    total += count
                    console.print(f"  [green]OK[/green] {bid}: {count} chunks")
            except Exception as e:
                console.print(f"  [red]FAIL[/red] {bid}: {e}")

        # Skill references
        for ref in SKILL_REFERENCES:
            path = Path(ref["path"])
            if path.exists():
                text = path.read_text(encoding="utf-8")
                chunks = chunk_markdown(text, ref["id"], ref["title"], ref["domains"])
                if chunks:
                    embs = embedder.embed([c.text for c in chunks]).tolist()
                    total += store.add_chunks(chunks, embs)

    console.print(f"\n[bold]Total: {total} chunks ingested. Store has {store.count} documents.[/bold]")


@knowledge_app.command("query")
def knowledge_query(
    question: str = typer.Argument(help="Natural language question"),
    top_k: int = typer.Option(5, help="Number of results"),
    domain: Optional[str] = typer.Option(None, help="Filter by domain"),
    book: Optional[str] = typer.Option(None, help="Filter by book_id"),
):
    """Query the knowledge base with a natural language question."""
    from abacus.knowledge.rag_engine import RAGEngine

    rag = RAGEngine()

    if rag.vector_store.count == 0:
        console.print("[yellow]Knowledge base is empty. Run 'abacus knowledge ingest' first.[/yellow]")
        raise typer.Exit(1)

    results = rag.query(question, top_k=top_k, domain=domain, book_id=book)

    if not results:
        console.print("[yellow]No results found.[/yellow]")
        return

    console.print(f"\n[bold]Results for:[/bold] {question}\n")
    for i, r in enumerate(results, 1):
        score_color = "green" if r.score > 0.5 else "yellow" if r.score > 0.3 else "red"
        console.print(f"[{score_color}][{i}] score={r.score:.3f}[/{score_color}]  {r.citation}")
        preview = r.text[:300].replace("\n", " ")
        if len(r.text) > 300:
            preview += "..."
        console.print(f"    {preview}\n")


@knowledge_app.command("stats")
def knowledge_stats():
    """Show knowledge base statistics."""
    from abacus.knowledge.vector_store import VectorStore

    store = VectorStore()

    if store.count == 0:
        console.print("[yellow]Knowledge base is empty.[/yellow]")
        return

    stats = store.get_book_stats()
    table = Table(title=f"Knowledge Base ({store.count} total chunks)")
    table.add_column("Source")
    table.add_column("Chunks", justify="right")
    for bid, count in sorted(stats.items(), key=lambda x: -x[1]):
        table.add_row(bid, str(count))
    console.print(table)


@knowledge_app.command("books")
def knowledge_books():
    """List all registered books and their status."""
    from abacus.knowledge.book_registry import BOOK_REGISTRY

    table = Table(title="Book Registry")
    table.add_column("ID")
    table.add_column("Title")
    table.add_column("Author")
    table.add_column("Year", justify="right")
    table.add_column("Status")
    table.add_column("Domains")

    for bid, b in BOOK_REGISTRY.items():
        status = "[green]OK[/green]" if b.path.exists() else "[red]MISSING[/red]"
        table.add_row(bid, b.title[:40], b.author[:25], str(b.year), status, ", ".join(b.domains[:3]))

    console.print(table)


# ── Strategy commands ──────────────────────────────────────


strategy_app = typer.Typer(help="Strategy library and backtesting")
app.add_typer(strategy_app, name="strategy")


@strategy_app.command("list")
def strategy_list():
    """List all available strategies and their book references."""
    from abacus.strategy.registry import list_strategies

    table = Table(title="Strategy Library (10 strategies from 14 books)")
    table.add_column("Name")
    table.add_column("Description")
    table.add_column("Domains")
    table.add_column("Books")
    table.add_column("Timeframes")

    for s in list_strategies():
        books = ", ".join(b.split("_")[0].title() for b in s["books"][:3])
        table.add_row(
            s["name"],
            s["description"][:50],
            ", ".join(s["domains"][:2]),
            books,
            ", ".join(s["timeframes"][:2]),
        )

    console.print(table)


@strategy_app.command("test")
def strategy_test(
    symbol: str = typer.Option("SPY", help="Symbol to test"),
    strategy: Optional[str] = typer.Option(None, help="Strategy name (default: all)"),
    period: str = typer.Option("2y", help="Data period (1y, 2y, 5y)"),
    capital: float = typer.Option(100_000, help="Starting capital"),
):
    """Backtest strategies on historical data."""
    import yfinance as yf

    from abacus.backtest.engine import BacktestEngine
    from abacus.strategy.registry import STRATEGY_REGISTRY, get_strategy

    console.print(f"\n[bold]Loading {symbol} data ({period})...[/bold]")
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period)

    if df.empty:
        console.print(f"[red]No data for {symbol}[/red]")
        raise typer.Exit(1)

    df.columns = [c.lower() for c in df.columns]
    required = ["open", "high", "low", "close", "volume"]
    df = df[[c for c in required if c in df.columns]]

    console.print(f"  {len(df)} bars: {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}")
    buy_hold = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
    console.print(f"  Buy & Hold: {buy_hold:+.1f}%\n")

    engine = BacktestEngine(initial_capital=capital)
    names = [strategy] if strategy else list(STRATEGY_REGISTRY.keys())

    results = []
    for name in names:
        try:
            strat = get_strategy(name, params={"symbol": symbol})
            result = engine.run(strat, df, symbol=symbol)
            results.append(result)
            color = "green" if result.total_return > 0 else "red"
            console.print(f"  [{color}]{name:<22} {result.total_return:>+7.1f}%  Sharpe:{result.sharpe_ratio:>6.2f}  Trades:{result.total_trades}[/{color}]")
        except Exception as e:
            console.print(f"  [red]{name}: {e}[/red]")

    if results:
        results.sort(key=lambda r: r.sharpe_ratio, reverse=True)
        best = results[0]
        console.print(f"\n[bold]Best: {best.strategy_name}[/bold] (Sharpe: {best.sharpe_ratio:.2f}, Return: {best.total_return:+.1f}%)")
        console.print(f"  Books: {', '.join(best.book_references)}")


# ── Train commands ─────────────────────────────────────────


train_app = typer.Typer(help="Model training and retraining")
app.add_typer(train_app, name="train")


@train_app.command("run")
def train_run(
    symbol: str = typer.Argument("SPY", help="Symbol to train"),
    period: str = typer.Option("5y", help="Data period"),
    model: str = typer.Option("lightgbm", help="Model type: xgboost or lightgbm"),
    all_features: bool = typer.Option(True, "--all-features/--base-only", help="Use all 9 feature groups"),
    optimize_trades: bool = typer.Option(False, "--optimize-trades", help="Also train trade optimizer"),
):
    """Train a model for a symbol and save to registry."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from abacus.data.store import DataStore
    from abacus.ml.model_registry import ModelRegistry
    from abacus.ml.retraining import RetrainingPipeline
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    registry = ModelRegistry(store)
    pipeline = RetrainingPipeline([symbol], registry, store)

    console.print(f"\n[bold]Training model for {symbol} ({period})...[/bold]")
    result = pipeline.retrain(symbol, period=period, trigger="manual", use_all_features=all_features)

    if result["status"] == "ok":
        console.print(f"\n[green]Training complete![/green]")
        console.print(f"  Version:  {result['version_id']}")
        console.print(f"  F1:       {result['metrics']['f1']:.3f}")
        console.print(f"  Samples:  {result['samples']}")
        console.print(f"  Features: {result['features']}")
        console.print(f"  Promoted: {'Yes' if result['promoted'] else 'No'}")
        if result.get("optimizer_version"):
            console.print(f"  Optimizer: {result['optimizer_version']}")

        # Train trade optimizer if requested explicitly
        if optimize_trades and not result.get("optimizer_version"):
            console.print(f"\n[bold]Training trade optimizer...[/bold]")
            # Delegate to the optimize train command logic
            import subprocess
            subprocess.run([
                sys.executable, "-m", "abacus.cli",
                "optimize", "train", symbol,
                "--trials", str(settings.optimizer.n_trials),
                "--period", period,
            ], check=False)
    else:
        console.print(f"\n[red]Training failed: {result.get('reason', 'unknown')}[/red]")

    store.close()


@train_app.command("check")
def train_check():
    """Check which symbols need retraining."""
    from abacus.data.store import DataStore
    from abacus.ml.model_registry import ModelRegistry
    from abacus.ml.retraining import RetrainingPipeline
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    registry = ModelRegistry(store)

    import json
    universe_path = Path(__file__).resolve().parent.parent / "data" / "symbol_universe.json"
    symbols = []
    if universe_path.exists():
        data = json.loads(universe_path.read_text())
        for mkt in data.get("markets", {}).values():
            symbols.extend(s["ticker"] for s in mkt.get("symbols", []))

    if not symbols:
        console.print("[yellow]No symbols in universe.[/yellow]")
        return

    pipeline = RetrainingPipeline(symbols, registry, store)

    table = Table(title="Retraining Status")
    table.add_column("Symbol")
    table.add_column("Needs Retrain")
    table.add_column("Reason")

    for sym in symbols:
        should, reason = pipeline.should_retrain(sym)
        color = "red" if should else "green"
        table.add_row(sym, f"[{color}]{'YES' if should else 'No'}[/{color}]", reason)

    console.print(table)
    store.close()


@train_app.command("daemon")
def train_daemon(
    interval: int = typer.Option(24, help="Hours between retrain checks"),
):
    """Run scheduled retraining daemon."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import json
    from abacus.data.store import DataStore
    from abacus.ml.model_registry import ModelRegistry
    from abacus.ml.retraining import RetrainingPipeline
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    registry = ModelRegistry(store)

    universe_path = Path(__file__).resolve().parent.parent / "data" / "symbol_universe.json"
    symbols = []
    if universe_path.exists():
        data = json.loads(universe_path.read_text())
        for mkt in data.get("markets", {}).values():
            symbols.extend(s["ticker"] for s in mkt.get("symbols", []))

    pipeline = RetrainingPipeline(symbols, registry, store)
    console.print(f"[bold]Starting retrain daemon ({len(symbols)} symbols, every {interval}h)...[/bold]")
    pipeline.run_scheduled(interval_hours=interval)


# ── Optimize commands ──────────────────────────────────────


optimize_app = typer.Typer(help="Trade optimizer — learn optimal parameters from data")
app.add_typer(optimize_app, name="optimize")


@optimize_app.command("train")
def optimize_train(
    symbol: str = typer.Argument(help="Symbol to train optimizer for"),
    trials: int = typer.Option(500, help="Number of backtest parameter trials"),
    period: str = typer.Option("5y", help="Data period"),
):
    """Train trade optimizer for a symbol by sweeping backtest parameters."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import yfinance as yf

    from abacus.data.store import DataStore
    from abacus.ml.model_registry import ModelRegistry
    from abacus.ml.trade_optimizer import TradeOptDataGenerator, TradeOptimizer
    from abacus.strategy.ensemble import EnsembleStrategy
    from config.settings import settings

    console.print(f"\n[bold]Training trade optimizer for {symbol}[/bold]")
    console.print(f"  Trials: {trials} | Period: {period}\n")

    # Fetch data
    console.print("Fetching data...")
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period)
    if df.empty:
        console.print(f"[red]No data for {symbol}[/red]")
        raise typer.Exit(1)
    df.columns = [c.lower() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]]
    console.print(f"  {len(df)} bars: {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}")

    # Build features
    console.print("Building features...")
    from abacus.ml.data_prep import build_feature_matrix
    features_df = build_feature_matrix(df, use_crisis=True, use_garch=True, use_lstm=False)
    features_df = features_df.dropna()
    console.print(f"  {len(features_df)} rows x {len(features_df.columns)} features")

    # Generate sweep data
    console.print(f"\nRunning {trials} backtest trials...")
    gen = TradeOptDataGenerator(n_trials=trials)
    strategy = EnsembleStrategy()
    training_data = gen.generate(symbol, df, strategy, features_df)

    if training_data.empty:
        console.print("[red]Sweep failed — no valid backtest results[/red]")
        raise typer.Exit(1)

    console.print(f"  Training data: {len(training_data)} rows")

    # Train optimizer
    console.print("\nTraining optimizer models...")
    optimizer = TradeOptimizer()
    metrics = optimizer.train(training_data)

    console.print(f"\n[green]Training complete![/green]")
    console.print(metrics.summary())

    # Save to registry
    store = DataStore(db_path=settings.db_path)
    registry = ModelRegistry(store)

    version_id = registry.save_model(
        optimizer, symbol,
        model_type="trade_optimizer",
        metrics=metrics.to_dict(),
        feature_count=metrics.n_features,
        sample_count=metrics.n_samples,
        training_period=f"{df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}",
        tags={"trigger": "manual", "trials": trials},
    )

    # Auto-promote
    registry.promote(version_id, "production")
    console.print(f"\n  Version: {version_id} (promoted to production)")

    store.close()


@optimize_app.command("compare")
def optimize_compare(
    symbol: str = typer.Argument(help="Symbol to compare"),
    period: str = typer.Option("2y", help="Evaluation period"),
    trials: int = typer.Option(100, help="Comparison trials"),
):
    """Compare optimizer vs hardcoded defaults on historical data."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import yfinance as yf

    from abacus.backtest.engine import BacktestEngine
    from abacus.data.store import DataStore
    from abacus.ml.model_registry import ModelRegistry
    from abacus.ml.trade_optimizer import SafetyGuardrails, TradeOptDataGenerator
    from abacus.strategy.ensemble import EnsembleStrategy
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    registry = ModelRegistry(store)

    # Check if optimizer exists
    try:
        optimizer = registry.load_model(symbol, "trade_optimizer", version="production")
        if optimizer is None or not hasattr(optimizer, "is_trained") or not optimizer.is_trained:
            console.print(f"[yellow]No trade optimizer for {symbol}. Run 'abacus optimize train {symbol}' first.[/yellow]")
            return
    except Exception:
        console.print(f"[yellow]No trade optimizer for {symbol}.[/yellow]")
        return

    # Fetch data
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period)
    df.columns = [c.lower() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]]

    strategy = EnsembleStrategy()

    # Backtest with hardcoded defaults
    engine_default = BacktestEngine(stop_loss_atr=2.0, take_profit_atr=3.0, risk_per_trade=0.02)
    result_default = engine_default.run(strategy, df, symbol=symbol)

    # Backtest with optimizer's recommended params
    from abacus.ml.data_prep import build_feature_matrix
    features = build_feature_matrix(df, use_crisis=True, use_garch=True, use_lstm=False).dropna()
    if not features.empty:
        params = optimizer.predict(features.iloc[[-1]])
        guardrails = SafetyGuardrails()
        safe_params = guardrails.apply(params, 0.7, "trending", symbol)
    else:
        safe_params = {"stop_atr": 2.0, "tp_atr": 3.0, "risk_pct": 0.02, "leverage": 1.0}

    engine_opt = BacktestEngine(
        stop_loss_atr=safe_params["stop_atr"],
        take_profit_atr=safe_params["tp_atr"],
        risk_per_trade=safe_params["risk_pct"],
    )
    result_opt = engine_opt.run(strategy, df, symbol=symbol)

    # Display comparison
    table = Table(title=f"Optimizer vs Defaults — {symbol} ({period})")
    table.add_column("Metric")
    table.add_column("Defaults", justify="right")
    table.add_column("Optimizer", justify="right")
    table.add_column("Delta", justify="right")

    metrics = [
        ("Return", result_default.total_return, result_opt.total_return, "%"),
        ("Sharpe", result_default.sharpe_ratio, result_opt.sharpe_ratio, ""),
        ("Max DD", result_default.max_drawdown, result_opt.max_drawdown, "%"),
        ("Win Rate", result_default.win_rate, result_opt.win_rate, "%"),
        ("Trades", result_default.total_trades, result_opt.total_trades, ""),
        ("Profit Factor", result_default.profit_factor, result_opt.profit_factor, ""),
    ]

    for name, v1, v2, unit in metrics:
        delta = v2 - v1
        # For Max DD, lower is better
        good = delta > 0 if name != "Max DD" else delta < 0
        color = "green" if good else "red" if delta != 0 else "dim"
        table.add_row(name, f"{v1:.2f}{unit}", f"{v2:.2f}{unit}", f"[{color}]{delta:+.2f}[/{color}]")

    console.print(table)

    console.print(f"\n  Optimizer params: stop={safe_params['stop_atr']:.2f} "
                  f"tp={safe_params['tp_atr']:.2f} risk={safe_params['risk_pct']:.3f} "
                  f"lev={safe_params['leverage']:.1f}")

    store.close()


@optimize_app.command("preview")
def optimize_preview(
    symbol: str = typer.Argument(help="Symbol to preview optimizer predictions"),
):
    """Show what the optimizer would recommend for a symbol right now."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import yfinance as yf

    from abacus.data.store import DataStore
    from abacus.ml.model_registry import ModelRegistry
    from abacus.ml.trade_optimizer import SafetyGuardrails
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    registry = ModelRegistry(store)

    try:
        optimizer = registry.load_model(symbol, "trade_optimizer", version="production")
        if optimizer is None or not optimizer.is_trained:
            console.print(f"[yellow]No trade optimizer for {symbol}.[/yellow]")
            return
    except Exception:
        console.print(f"[yellow]No trade optimizer for {symbol}.[/yellow]")
        return

    # Fetch latest data
    ticker = yf.Ticker(symbol)
    df = ticker.history(period="2y")
    df.columns = [c.lower() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]]

    from abacus.ml.data_prep import build_feature_matrix
    features = build_feature_matrix(df, use_crisis=True, use_garch=True, use_lstm=False).dropna()

    if features.empty:
        console.print("[red]Could not build features.[/red]")
        return

    raw_params = optimizer.predict(features.iloc[[-1]])
    guardrails = SafetyGuardrails()

    console.print(f"\n[bold]Trade Optimizer Preview — {symbol}[/bold]\n")
    console.print(f"[dim]Raw model predictions:[/dim]")
    console.print(f"  Stop ATR:    {raw_params.get('stop_atr', 0):.3f}")
    console.print(f"  TP ATR:      {raw_params.get('tp_atr', 0):.3f}")
    console.print(f"  Risk %:      {raw_params.get('risk_pct', 0):.4f}")
    console.print(f"  Leverage:    {raw_params.get('leverage', 0):.2f}")

    # Show with different confidence levels
    for prob, label in [(0.55, "Low (55%)"), (0.70, "Medium (70%)"), (0.85, "High (85%)"), (0.95, "Very High (95%)")]:
        for regime in ["trending", "volatile", "crisis"]:
            safe = guardrails.apply(raw_params, prob, regime, symbol)
            console.print(f"\n  [bold]ML={label}, Regime={regime}:[/bold]")
            console.print(f"    Stop: {safe['stop_atr']:.2f} ATR | TP: {safe['tp_atr']:.2f} ATR | "
                         f"Risk: {safe['risk_pct']:.3f} | Lev: {safe['leverage']:.1f}x")

    # Defaults for comparison
    console.print(f"\n[dim]Current defaults: Stop=2.0 ATR, TP=1.5/2.5/4.0 R, Risk=2%, Lev=1.0x[/dim]")
    store.close()


# ── Model registry commands ────────────────────────────────


models_app = typer.Typer(help="Model registry management")
app.add_typer(models_app, name="models")


@models_app.command("list")
def models_list(
    symbol: Optional[str] = typer.Argument(None, help="Filter by symbol"),
):
    """List model versions in the registry."""
    from abacus.data.store import DataStore
    from abacus.ml.model_registry import ModelRegistry
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    registry = ModelRegistry(store)

    if symbol:
        versions = registry.list_versions(symbol)
    else:
        rows = store.conn.execute("SELECT DISTINCT symbol FROM model_registry").fetchall()
        versions = []
        for r in rows:
            versions.extend(registry.list_versions(r[0]))

    if not versions:
        console.print("[yellow]No models in registry. Run 'abacus train run <symbol>' first.[/yellow]")
        return

    table = Table(title="Model Registry")
    table.add_column("Version ID")
    table.add_column("Symbol")
    table.add_column("Type")
    table.add_column("Stage")
    table.add_column("F1", justify="right")
    table.add_column("Features", justify="right")
    table.add_column("Samples", justify="right")
    table.add_column("Created")

    for v in versions:
        f1 = v.metrics.get("f1", v.metrics.get("mean_f1", 0))
        stage_color = {"production": "green", "staging": "yellow"}.get(v.stage, "dim")
        table.add_row(
            v.version_id, v.symbol, v.model_type,
            f"[{stage_color}]{v.stage}[/{stage_color}]",
            f"{f1:.3f}",
            str(v.feature_count), str(v.sample_count),
            v.created_at.strftime("%Y-%m-%d %H:%M") if hasattr(v.created_at, "strftime") else str(v.created_at),
        )

    console.print(table)
    store.close()


@models_app.command("compare")
def models_compare(
    v1: str = typer.Argument(help="First version ID"),
    v2: str = typer.Argument(help="Second version ID"),
):
    """Compare metrics between two model versions."""
    from abacus.data.store import DataStore
    from abacus.ml.model_registry import ModelRegistry
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    registry = ModelRegistry(store)

    result = registry.compare_versions(v1, v2)

    table = Table(title=f"Comparison: {v1} vs {v2}")
    table.add_column("Metric")
    table.add_column("V1", justify="right")
    table.add_column("V2", justify="right")
    table.add_column("Delta", justify="right")

    for metric, vals in result["deltas"].items():
        delta = vals["delta"]
        color = "green" if delta > 0 else "red" if delta < 0 else "dim"
        table.add_row(metric, f"{vals['v1']:.4f}", f"{vals['v2']:.4f}", f"[{color}]{delta:+.4f}[/{color}]")

    console.print(table)
    store.close()


@models_app.command("promote")
def models_promote(
    version_id: str = typer.Argument(help="Version to promote"),
    stage: str = typer.Option("production", help="Target stage: staging or production"),
):
    """Promote a model version to a new stage."""
    from abacus.data.store import DataStore
    from abacus.ml.model_registry import ModelRegistry
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    registry = ModelRegistry(store)

    registry.promote(version_id, stage)
    console.print(f"[green]Promoted {version_id} to {stage}[/green]")
    store.close()


# ── Signal commands ────────────────────────────────────────


signals_app = typer.Typer(help="Live signal generation")
app.add_typer(signals_app, name="signals")


@signals_app.command("scan")
def signals_scan(
    market: Optional[str] = typer.Option(None, help="Market filter: egx, us, crypto, commodities"),
    threshold: float = typer.Option(0.55, help="ML probability threshold"),
):
    """Scan all symbols for trading signals."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from abacus.data.store import DataStore
    from abacus.live.signal_engine import SignalEngine
    from abacus.ml.model_registry import ModelRegistry
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    registry = ModelRegistry(store)
    engine = SignalEngine(store, registry, ml_threshold=threshold)

    # Add Telegram notifier if configured
    if settings.monitoring.telegram_bot_token and settings.monitoring.telegram_chat_id:
        from abacus.live.telegram_bot import TelegramNotifier
        notifier = TelegramNotifier(
            settings.monitoring.telegram_bot_token,
            settings.monitoring.telegram_chat_id,
        )
        engine.add_notifier(notifier)

    results = engine.scan_all(market=market)

    if not results:
        console.print("[yellow]No signals found above threshold.[/yellow]")
        return

    table = Table(title=f"Trading Signals (threshold={threshold})")
    table.add_column("Symbol")
    table.add_column("Dir")
    table.add_column("ML%", justify="right")
    table.add_column("Entry", justify="right")
    table.add_column("Stop", justify="right")
    table.add_column("TP1/TP2/TP3", justify="right")
    table.add_column("Shares", justify="right")
    table.add_column("Risk$", justify="right")
    table.add_column("R:R")
    table.add_column("Regime")

    for symbol, signals in results.items():
        for sig in signals:
            color = "green" if sig.direction == "long" else "red"
            table.add_row(
                symbol,
                f"[{color}]{sig.direction.upper()}[/{color}]",
                f"{sig.ml_probability:.0%}",
                f"{sig.entry_price:.2f}",
                f"{sig.stop_price:.2f}",
                f"{sig.tp1_price:.1f}/{sig.tp2_price:.1f}/{sig.tp3_price:.1f}",
                f"{sig.position_size_shares:.0f}",
                f"${sig.dollar_risk:,.0f}",
                f"{sig.risk_reward_tp1:.1f}/{sig.risk_reward_tp2:.1f}/{sig.risk_reward_tp3:.1f}",
                sig.regime,
            )

    console.print(table)
    total_risk = sum(s.dollar_risk for sigs in results.values() for s in sigs)
    console.print(f"\n{sum(len(s) for s in results.values())} signals | Total risk: ${total_risk:,.0f}")
    store.close()


@signals_app.command("generate")
def signals_generate(
    symbol: str = typer.Argument(help="Symbol to generate signals for"),
    threshold: float = typer.Option(0.55, help="ML probability threshold"),
):
    """Generate signals for a single symbol."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from abacus.data.store import DataStore
    from abacus.live.signal_engine import SignalEngine
    from abacus.ml.model_registry import ModelRegistry
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    registry = ModelRegistry(store)
    engine = SignalEngine(store, registry, ml_threshold=threshold)

    signals = engine.generate_signals(symbol)

    if not signals:
        console.print(f"[yellow]No signals for {symbol} above threshold {threshold}[/yellow]")
    else:
        for sig in signals:
            emoji = "[green]LONG[/green]" if sig.direction == "long" else "[red]SHORT[/red]"
            console.print(f"\n  {emoji} {sig.symbol}  (ML: {sig.ml_probability:.0%} | Regime: {sig.regime})")
            console.print(f"\n  [bold]Entry Plan[/bold]")
            console.print(f"    Entry:      {sig.entry_price:.2f}")
            console.print(f"    Limit Zone: {sig.entry_zone_low:.2f} — {sig.entry_zone_high:.2f}")
            console.print(f"\n  [bold]Stop Loss[/bold]")
            console.print(f"    Stop:       {sig.stop_price:.2f}  ({sig.stop_pct:.1f}% risk)")
            console.print(f"    Trail Stop: {sig.trail_stop_price:.2f}")
            console.print(f"\n  [bold]Take Profits[/bold]")
            console.print(f"    TP1: {sig.tp1_price:.2f}  (R:R {sig.risk_reward_tp1:.1f}x) — exit {sig.partial_exit_pcts[0]:.0%}")
            console.print(f"    TP2: {sig.tp2_price:.2f}  (R:R {sig.risk_reward_tp2:.1f}x) — exit {sig.partial_exit_pcts[1]:.0%}")
            console.print(f"    TP3: {sig.tp3_price:.2f}  (R:R {sig.risk_reward_tp3:.1f}x) — exit {sig.partial_exit_pcts[2]:.0%}")
            console.print(f"\n  [bold]Position Sizing[/bold]")
            console.print(f"    Shares:     {sig.position_size_shares:.0f}")
            console.print(f"    Value:      ${sig.position_value:,.0f}")
            console.print(f"    Risk:       ${sig.dollar_risk:,.0f} ({sig.risk_pct_of_account:.1f}% of account)")
            if sig.leverage > 1.0:
                console.print(f"    Leverage:   {sig.leverage:.1f}x → Exposure: ${sig.effective_exposure:,.0f}")
            console.print(f"\n  ATR: {sig.atr:.2f} ({sig.atr_pct:.1f}%) | Vol: {sig.volume_ratio:.1f}x avg")
            console.print(f"  Model: {sig.model_version}")
            if sig.contributing_strategies:
                console.print(f"  Strategies: {', '.join(sig.contributing_strategies)}")

    store.close()


# ── Trade journal commands ──────────────────────────────────


trade_app = typer.Typer(help="Trade execution tracking")
app.add_typer(trade_app, name="trade")


@trade_app.command("execute")
def trade_execute(
    signal_id: str = typer.Argument(help="Signal ID to execute"),
    price: float = typer.Option(..., help="Execution price"),
    qty: float = typer.Option(..., help="Quantity"),
    notes: str = typer.Option("", help="Trade notes"),
):
    """Record a trade execution."""
    from abacus.data.store import DataStore
    from abacus.live.trade_journal import TradeJournal
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    journal = TradeJournal(store)

    entry_id = journal.record_execution(signal_id, price, qty, notes=notes)
    console.print(f"[green]Recorded execution: {entry_id}[/green]")
    store.close()


@trade_app.command("exit")
def trade_exit(
    signal_id: str = typer.Argument(help="Signal ID to exit"),
    price: float = typer.Option(..., help="Exit price"),
    reason: str = typer.Option("manual", help="Exit reason: target_hit, stop_hit, manual, time_exit"),
    notes: str = typer.Option("", help="Exit notes"),
):
    """Record a trade exit."""
    from abacus.data.store import DataStore
    from abacus.live.trade_journal import TradeJournal
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    journal = TradeJournal(store)

    result = journal.record_exit(signal_id, price, exit_reason=reason, notes=notes)
    if result:
        pnl = result["pnl"]
        color = "green" if pnl > 0 else "red"
        console.print(f"[{color}]Exit recorded: P&L = {pnl:+.2f} ({result['pnl_pct']:+.1f}%)[/{color}]")
    else:
        console.print("[red]No open trade found for that signal.[/red]")

    store.close()


@trade_app.command("positions")
def trade_positions():
    """Show open positions."""
    from abacus.data.store import DataStore
    from abacus.live.trade_journal import TradeJournal
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    journal = TradeJournal(store)
    positions = journal.get_open_positions()

    if positions.empty:
        console.print("[yellow]No open positions.[/yellow]")
    else:
        console.print(f"\n[bold]{len(positions)} open positions:[/bold]\n")
        console.print(positions.to_string(index=False))

    store.close()


@trade_app.command("report")
def trade_report(
    symbol: Optional[str] = typer.Option(None, help="Filter by symbol"),
    period: str = typer.Option("3m", help="Period: 1w, 1m, 3m, 6m, 1y"),
):
    """Performance report from trade journal."""
    from abacus.data.store import DataStore
    from abacus.live.trade_journal import TradeJournal
    from config.settings import settings

    store = DataStore(db_path=settings.db_path)
    journal = TradeJournal(store)
    report = journal.performance_report(symbol=symbol, period=period)

    if report["total_trades"] == 0:
        console.print("[yellow]No closed trades to report on.[/yellow]")
        return

    console.print(f"\n[bold]Performance Report ({period})[/bold]")
    if symbol:
        console.print(f"  Symbol: {symbol}")
    console.print(f"  Total Trades:   {report['total_trades']}")
    console.print(f"  Win Rate:       {report['win_rate']:.0f}%")
    console.print(f"  Total P&L:      {report['total_pnl']:+,.2f}")
    console.print(f"  Avg P&L:        {report['avg_pnl']:+,.2f}")
    console.print(f"  Avg P&L %:      {report['avg_pnl_pct']:+.1f}%")
    console.print(f"  Profit Factor:  {report['profit_factor']:.2f}")
    console.print(f"  Best Trade:     {report['best_trade']:+.1f}%")
    console.print(f"  Worst Trade:    {report['worst_trade']:+.1f}%")
    console.print(f"  Symbols Traded: {report['symbols_traded']}")

    store.close()


# ── Dashboard command ──────────────────────────────────────


@app.command("dashboard")
def dashboard():
    """Launch the Streamlit dashboard."""
    import subprocess
    dashboard_path = Path(__file__).resolve().parent / "live" / "dashboard.py"
    console.print(f"[bold]Launching Abacus Dashboard...[/bold]")
    subprocess.run(["streamlit", "run", str(dashboard_path)], check=False)


# ── Telegram command ───────────────────────────────────────


@app.command("telegram-test")
def telegram_test():
    """Test Telegram bot connection."""
    from config.settings import settings

    if not settings.monitoring.telegram_bot_token:
        console.print("[red]TELEGRAM_BOT_TOKEN not set in .env[/red]")
        return
    if not settings.monitoring.telegram_chat_id:
        console.print("[red]TELEGRAM_CHAT_ID not set in .env[/red]")
        return

    from abacus.live.telegram_bot import TelegramNotifier
    notifier = TelegramNotifier(
        settings.monitoring.telegram_bot_token,
        settings.monitoring.telegram_chat_id,
    )

    if notifier.test_connection():
        console.print("[green]Telegram bot connected successfully![/green]")
    else:
        console.print("[red]Telegram connection failed. Check your token and chat ID.[/red]")


# ── Info command ────────────────────────────────────────────


@app.command("info")
def info():
    """Show Abacus Engine status and configuration."""
    import json
    from config.settings import settings

    console.print("\n[bold]Abacus Engine v0.1.0[/bold]")
    console.print(f"Database: {settings.db_path}")
    console.print(f"Binance testnet: {settings.binance.testnet}")
    console.print(f"Binance API key: {'configured' if settings.binance.api_key else 'not set'}")
    console.print(f"Polygon API key: {'configured' if settings.polygon.api_key else 'not set'}")
    console.print(f"Alpaca API key: {'configured' if settings.alpaca.api_key else 'not set'}")
    console.print(f"Telegram: {'configured' if settings.monitoring.telegram_bot_token else 'not set'}")
    console.print(f"EODHD: {'configured' if settings.egx.eodhd_api_key else 'not set'}")

    # Symbol universe
    universe_path = Path(__file__).resolve().parent.parent / "data" / "symbol_universe.json"
    if universe_path.exists():
        data = json.loads(universe_path.read_text())
        total = sum(len(m.get("symbols", [])) for m in data.get("markets", {}).values())
        markets = list(data.get("markets", {}).keys())
        console.print(f"Universe: {total} symbols across {', '.join(markets)}")

    # Model count
    try:
        from abacus.data.store import DataStore
        from abacus.ml.model_registry import ModelRegistry
        store = DataStore(db_path=settings.db_path)
        registry = ModelRegistry(store)
        count = store.conn.execute("SELECT COUNT(*) FROM model_registry").fetchone()[0]
        prod = store.conn.execute("SELECT COUNT(*) FROM model_registry WHERE stage = 'production'").fetchone()[0]
        console.print(f"Models: {count} total, {prod} in production")
        store.close()
    except Exception:
        pass


if __name__ == "__main__":
    app()

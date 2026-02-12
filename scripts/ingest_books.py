#!/usr/bin/env python3
"""Process all 14 books + skills reference docs into the ChromaDB vector store.

Usage:
    python scripts/ingest_books.py
    python scripts/ingest_books.py --book de_prado_2018
    python scripts/ingest_books.py --skills-only
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from abacus.knowledge.book_registry import BOOK_REGISTRY, SKILL_REFERENCES
from abacus.knowledge.chunker import chunk_book, chunk_markdown
from abacus.knowledge.embeddings import EmbeddingEngine
from abacus.knowledge.pdf_extractor import extract_pdf
from abacus.knowledge.vector_store import VectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def ingest_book(book_id: str, embedder: EmbeddingEngine, store: VectorStore) -> int:
    """Process a single book: extract -> chunk -> embed -> store."""
    book = BOOK_REGISTRY.get(book_id)
    if not book:
        logger.error("Unknown book_id: %s", book_id)
        return 0

    if not book.path.exists():
        logger.error("PDF not found: %s", book.path)
        return 0

    logger.info("=" * 60)
    logger.info("Processing: %s (%s)", book.title, book.author)
    logger.info("=" * 60)

    # 1. Extract
    extracted = extract_pdf(
        book.path,
        book_id=book.id,
        title=book.title,
        author=book.author,
    )

    # 2. Chunk
    chunks = chunk_book(extracted, domains=book.domains)
    logger.info("  Created %d chunks", len(chunks))

    if not chunks:
        logger.warning("  No chunks created — skipping")
        return 0

    # 3. Embed
    texts = [c.text for c in chunks]
    logger.info("  Embedding %d chunks...", len(texts))
    embeddings_array = embedder.embed(texts)
    embeddings_list = embeddings_array.tolist()

    # 4. Store
    count = store.add_chunks(chunks, embeddings_list)
    logger.info("  Stored %d chunks in vector store", count)

    return count


def ingest_skill_references(embedder: EmbeddingEngine, store: VectorStore) -> int:
    """Process skills library reference markdown files."""
    total = 0

    for ref in SKILL_REFERENCES:
        path = Path(ref["path"])
        if not path.exists():
            logger.warning("Skill reference not found: %s", path)
            continue

        logger.info("Processing skill reference: %s", ref["title"])

        text = path.read_text(encoding="utf-8")
        chunks = chunk_markdown(
            text,
            source_id=ref["id"],
            title=ref["title"],
            domains=ref["domains"],
        )

        if not chunks:
            continue

        texts = [c.text for c in chunks]
        embeddings_array = embedder.embed(texts)
        embeddings_list = embeddings_array.tolist()

        count = store.add_chunks(chunks, embeddings_list)
        total += count
        logger.info("  Stored %d chunks from %s", count, ref["title"])

    return total


def main():
    parser = argparse.ArgumentParser(description="Ingest books into vector store")
    parser.add_argument("--book", type=str, default=None, help="Specific book_id to process")
    parser.add_argument("--skills-only", action="store_true", help="Only process skill references")
    parser.add_argument("--list", action="store_true", help="List available books")
    args = parser.parse_args()

    if args.list:
        print("\nAvailable books:")
        for bid, book in BOOK_REGISTRY.items():
            exists = "OK" if book.path.exists() else "MISSING"
            print(f"  [{exists}] {bid}: {book.title} ({book.author}, {book.year})")
        print(f"\nSkill references: {len(SKILL_REFERENCES)}")
        return

    # Initialize
    embedder = EmbeddingEngine()
    store = VectorStore()

    total_chunks = 0

    if args.skills_only:
        total_chunks = ingest_skill_references(embedder, store)
    elif args.book:
        total_chunks = ingest_book(args.book, embedder, store)
    else:
        # Process all books
        for book_id in BOOK_REGISTRY:
            try:
                count = ingest_book(book_id, embedder, store)
                total_chunks += count
            except Exception:
                logger.exception("Failed to process %s", book_id)

        # Also process skill references
        total_chunks += ingest_skill_references(embedder, store)

    logger.info("=" * 60)
    logger.info("INGESTION COMPLETE")
    logger.info("Total chunks in vector store: %d", store.count)
    logger.info("=" * 60)

    # Print stats
    stats = store.get_book_stats()
    for bid, count in sorted(stats.items()):
        print(f"  {bid}: {count} chunks")


if __name__ == "__main__":
    main()

"""RAG query engine — search the book knowledge base with natural language."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from abacus.knowledge.embeddings import EmbeddingEngine
from abacus.knowledge.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """A single retrieved chunk with citation."""
    text: str
    book_id: str
    book_title: str
    author: str
    chapter: int
    chapter_title: str
    page_start: int
    content_type: str
    domains: str
    distance: float
    score: float  # 1 - distance (cosine similarity)

    @property
    def citation(self) -> str:
        parts = [self.book_title]
        if self.author:
            parts.append(f"by {self.author}")
        if self.chapter:
            ch = f"Ch. {self.chapter}"
            if self.chapter_title:
                ch += f": {self.chapter_title}"
            parts.append(ch)
        if self.page_start:
            parts.append(f"p. {self.page_start}")
        return " — ".join(parts)


class RAGEngine:
    """Query the knowledge base and retrieve relevant book excerpts.

    Usage:
        rag = RAGEngine()
        results = rag.query("What is the triple barrier method?")
        for r in results:
            print(r.citation)
            print(r.text[:200])
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedding_engine: Optional[EmbeddingEngine] = None,
    ) -> None:
        self.vector_store = vector_store or VectorStore()
        self.embeddings = embedding_engine or EmbeddingEngine()

    def query(
        self,
        question: str,
        top_k: int = 5,
        domain: Optional[str] = None,
        book_id: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> list[RetrievalResult]:
        """Query the knowledge base with a natural language question.

        Args:
            question: Natural language query
            top_k: Number of results to return
            domain: Filter by domain (e.g., "ml", "risk", "derivatives")
            book_id: Filter by specific book
            content_type: Filter by content type (prose, formula, table, example)

        Returns:
            List of RetrievalResult with text, citation, and relevance score.
        """
        query_embedding = self.embeddings.embed_single(question).tolist()

        hits = self.vector_store.query(
            query_embedding=query_embedding,
            top_k=top_k,
            domain=domain,
            book_id=book_id,
            content_type=content_type,
        )

        results: list[RetrievalResult] = []
        for hit in hits:
            meta = hit["metadata"]
            distance = hit["distance"]
            results.append(RetrievalResult(
                text=hit["text"],
                book_id=meta.get("book_id", ""),
                book_title=meta.get("book_title", ""),
                author=meta.get("author", ""),
                chapter=int(meta.get("chapter", 0)),
                chapter_title=meta.get("chapter_title", ""),
                page_start=int(meta.get("page_start", 0)),
                content_type=meta.get("content_type", "prose"),
                domains=meta.get("domains", ""),
                distance=distance,
                score=1.0 - distance,
            ))

        return results

    def query_formatted(
        self,
        question: str,
        top_k: int = 5,
        max_chars: int = 500,
        **kwargs,
    ) -> str:
        """Query and return a formatted string with citations."""
        results = self.query(question, top_k=top_k, **kwargs)

        if not results:
            return "No relevant results found."

        lines = [f"Query: {question}", f"Found {len(results)} results:", ""]

        for i, r in enumerate(results, 1):
            preview = r.text[:max_chars].replace("\n", " ")
            if len(r.text) > max_chars:
                preview += "..."
            lines.append(f"[{i}] (score: {r.score:.3f}) {r.citation}")
            lines.append(f"    {preview}")
            lines.append("")

        return "\n".join(lines)

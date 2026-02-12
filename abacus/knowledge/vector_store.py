"""ChromaDB vector store for book knowledge."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from abacus.knowledge.chunker import Chunk

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION = "abacus_knowledge"
DEFAULT_DB_DIR = Path(r"C:\Users\V\Desktop\The abacus journalis\abacus-engine\data\chromadb")


class VectorStore:
    """Persistent ChromaDB vector store wrapping the knowledge base."""

    def __init__(
        self,
        persist_dir: str | Path = DEFAULT_DB_DIR,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> None:
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDB collection '%s': %d documents",
            collection_name, self._collection.count(),
        )

    @property
    def count(self) -> int:
        return self._collection.count()

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        """Add chunks with pre-computed embeddings to the store.

        Returns number of chunks added.
        """
        if not chunks:
            return 0

        ids = [f"{c.book_id}_ch{c.chapter or 0}_idx{c.chunk_index}" for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [c.metadata for c in chunks]

        # ChromaDB handles dedup by ID — re-adding updates
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        logger.info("Upserted %d chunks into vector store", len(chunks))
        return len(chunks)

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        domain: Optional[str] = None,
        book_id: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> list[dict]:
        """Query the vector store.

        Returns list of {"text": str, "metadata": dict, "distance": float}.
        """
        where_filters: dict = {}
        if book_id:
            where_filters["book_id"] = book_id
        if content_type:
            where_filters["content_type"] = content_type

        # ChromaDB requires where filter if any conditions
        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
        }
        if where_filters:
            if len(where_filters) == 1:
                key, val = next(iter(where_filters.items()))
                kwargs["where"] = {key: val}
            else:
                kwargs["where"] = {"$and": [{k: v} for k, v in where_filters.items()]}

        results = self._collection.query(**kwargs)

        # Flatten results
        hits: list[dict] = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"][0]):
                hits.append({
                    "text": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 0.0,
                    "id": results["ids"][0][i] if results["ids"] else "",
                })

        # If domain filter requested, post-filter (ChromaDB doesn't support CONTAINS on strings well)
        if domain:
            hits = [h for h in hits if domain in h["metadata"].get("domains", "")]

        return hits

    def delete_book(self, book_id: str) -> int:
        """Delete all chunks for a given book."""
        # Get all IDs for this book
        results = self._collection.get(
            where={"book_id": book_id},
        )
        if results and results["ids"]:
            self._collection.delete(ids=results["ids"])
            logger.info("Deleted %d chunks for book %s", len(results["ids"]), book_id)
            return len(results["ids"])
        return 0

    def get_book_stats(self) -> dict[str, int]:
        """Return chunk count per book_id."""
        # Get all metadata
        results = self._collection.get(include=["metadatas"])
        stats: dict[str, int] = {}
        if results and results["metadatas"]:
            for meta in results["metadatas"]:
                bid = meta.get("book_id", "unknown")
                stats[bid] = stats.get(bid, 0) + 1
        return stats

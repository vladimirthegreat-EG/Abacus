"""Semantic chunking for book content.

Splits extracted text into chunks suitable for embedding and retrieval,
preserving metadata about source book, chapter, and content type.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from abacus.knowledge.pdf_extractor import ExtractedBook, detect_chapters


@dataclass
class Chunk:
    """A single chunk of text ready for embedding."""
    text: str
    book_id: str
    book_title: str
    author: str
    chapter: Optional[int] = None
    chapter_title: Optional[str] = None
    page_start: int = 0
    page_end: int = 0
    content_type: str = "prose"  # prose, formula, table, example
    domains: list[str] = field(default_factory=list)
    chunk_index: int = 0

    @property
    def metadata(self) -> dict:
        """Flat metadata dict for vector store."""
        return {
            "book_id": self.book_id,
            "book_title": self.book_title,
            "author": self.author,
            "chapter": self.chapter or 0,
            "chapter_title": self.chapter_title or "",
            "page_start": self.page_start,
            "page_end": self.page_end,
            "content_type": self.content_type,
            "domains": ",".join(self.domains),
            "chunk_index": self.chunk_index,
        }


# Target chunk size in characters (roughly 500-800 tokens)
TARGET_CHUNK_SIZE = 2000
OVERLAP_SIZE = 200
MIN_CHUNK_SIZE = 100


def chunk_book(
    extracted: ExtractedBook,
    domains: list[str] | None = None,
    target_size: int = TARGET_CHUNK_SIZE,
    overlap: int = OVERLAP_SIZE,
) -> list[Chunk]:
    """Split an extracted book into semantic chunks.

    Strategy:
    1. Detect chapter boundaries
    2. Within each chapter, split at paragraph boundaries
    3. Keep formulas with surrounding context intact
    4. Add overlap between consecutive chunks
    """
    chapters = detect_chapters(extracted)
    chunks: list[Chunk] = []
    chunk_idx = 0
    domains = domains or []

    if not chapters:
        # No chapters detected — treat the whole book as one chapter
        chapters = [{"chapter": 0, "title": "", "start_page": 1, "end_page": extracted.total_pages}]

    for ch in chapters:
        # Gather text for this chapter
        ch_pages = [
            p for p in extracted.pages
            if ch["start_page"] <= p.page_number <= ch["end_page"]
        ]
        if not ch_pages:
            continue

        ch_text = "\n\n".join(p.text for p in ch_pages)

        # Split into paragraphs
        paragraphs = _split_paragraphs(ch_text)

        # Accumulate paragraphs into chunks of target size
        current_text = ""
        current_page_start = ch_pages[0].page_number

        for para in paragraphs:
            if len(current_text) + len(para) > target_size and len(current_text) > MIN_CHUNK_SIZE:
                # Emit chunk
                content_type = _classify_content(current_text)
                chunks.append(Chunk(
                    text=current_text.strip(),
                    book_id=extracted.book_id,
                    book_title=extracted.title,
                    author=extracted.author,
                    chapter=ch["chapter"],
                    chapter_title=ch["title"],
                    page_start=current_page_start,
                    page_end=ch["end_page"],
                    content_type=content_type,
                    domains=domains,
                    chunk_index=chunk_idx,
                ))
                chunk_idx += 1

                # Start new chunk with overlap
                if overlap > 0 and len(current_text) > overlap:
                    current_text = current_text[-overlap:]
                else:
                    current_text = ""

            current_text += "\n\n" + para if current_text else para

        # Final chunk for this chapter
        if current_text.strip() and len(current_text.strip()) >= MIN_CHUNK_SIZE:
            chunks.append(Chunk(
                text=current_text.strip(),
                book_id=extracted.book_id,
                book_title=extracted.title,
                author=extracted.author,
                chapter=ch["chapter"],
                chapter_title=ch["title"],
                page_start=current_page_start,
                page_end=ch["end_page"],
                content_type=_classify_content(current_text),
                domains=domains,
                chunk_index=chunk_idx,
            ))
            chunk_idx += 1

    return chunks


def chunk_markdown(
    text: str,
    source_id: str,
    title: str,
    domains: list[str] | None = None,
    target_size: int = TARGET_CHUNK_SIZE,
) -> list[Chunk]:
    """Chunk a markdown reference file (from skills library)."""
    chunks: list[Chunk] = []
    domains = domains or []

    # Split on headers
    sections = re.split(r"\n(?=#{1,3}\s)", text)

    chunk_idx = 0
    for section in sections:
        if not section.strip() or len(section.strip()) < MIN_CHUNK_SIZE:
            continue

        # If section is too large, split further
        if len(section) > target_size * 2:
            paragraphs = _split_paragraphs(section)
            current = ""
            for para in paragraphs:
                if len(current) + len(para) > target_size and len(current) > MIN_CHUNK_SIZE:
                    chunks.append(Chunk(
                        text=current.strip(),
                        book_id=source_id,
                        book_title=title,
                        author="Skills Library",
                        content_type=_classify_content(current),
                        domains=domains,
                        chunk_index=chunk_idx,
                    ))
                    chunk_idx += 1
                    current = ""
                current += "\n\n" + para if current else para
            if current.strip() and len(current.strip()) >= MIN_CHUNK_SIZE:
                chunks.append(Chunk(
                    text=current.strip(),
                    book_id=source_id,
                    book_title=title,
                    author="Skills Library",
                    content_type=_classify_content(current),
                    domains=domains,
                    chunk_index=chunk_idx,
                ))
                chunk_idx += 1
        else:
            chunks.append(Chunk(
                text=section.strip(),
                book_id=source_id,
                book_title=title,
                author="Skills Library",
                content_type=_classify_content(section),
                domains=domains,
                chunk_index=chunk_idx,
            ))
            chunk_idx += 1

    return chunks


def _split_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs at double newlines or section breaks."""
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def _classify_content(text: str) -> str:
    """Classify chunk as prose, formula, table, or example."""
    formula_chars = set("=∑∫∂∏√∞±≈≤≥∈∉∀∃∧∨¬⊂⊃∪∩")
    formula_density = sum(1 for c in text if c in formula_chars) / max(len(text), 1)

    if formula_density > 0.02:
        return "formula"
    if re.search(r"\|.*\|.*\|", text):
        return "table"
    if re.search(r"(?i)example|illustration|case study", text[:200]):
        return "example"
    return "prose"

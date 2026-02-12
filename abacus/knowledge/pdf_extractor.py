"""PDF text extraction pipeline using PyMuPDF.

Handles the 14 finance books which span different publisher formats
(Wiley, Springer, Palgrave, McGraw-Hill, Basic Books, Pearson).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class PageContent:
    """Extracted content from a single page."""
    page_number: int
    text: str
    has_tables: bool = False
    has_formulas: bool = False


@dataclass
class ExtractedBook:
    """Full extraction result for a book."""
    book_id: str
    title: str
    author: str
    total_pages: int
    pages: list[PageContent] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())


# Heuristic patterns for detecting mathematical formulas
_FORMULA_PATTERNS = [
    r"[=∑∫∂∏√∞±≈≤≥∈∉∀∃∧∨¬⊂⊃∪∩]",  # math symbols
    r"\b[A-Z]\s*\(\s*[a-z]\s*\)",  # function notation like f(x)
    r"\b(?:ln|log|exp|sin|cos|max|min|arg|lim|sup|inf)\b",
    r"\\frac|\\sum|\\int|\\partial",  # LaTeX remnants
]
_FORMULA_RE = re.compile("|".join(_FORMULA_PATTERNS))

# Patterns suggesting a header/chapter title
_HEADER_PATTERNS = [
    re.compile(r"^(?:CHAPTER|Chapter|PART|Part)\s+\d+", re.MULTILINE),
    re.compile(r"^\d+\.\d+\s+[A-Z]", re.MULTILINE),  # 1.1 Section Title
    re.compile(r"^[A-Z][A-Z\s]{10,}$", re.MULTILINE),  # ALL CAPS TITLE
]


def extract_pdf(pdf_path: str | Path, book_id: str = "",
                title: str = "", author: str = "") -> ExtractedBook:
    """Extract text from a PDF file.

    Uses PyMuPDF (fitz) for fast text extraction.
    """
    import fitz  # PyMuPDF

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    logger.info("Extracting %s (%s)", title or pdf_path.name, pdf_path.name)

    doc = fitz.open(str(pdf_path))
    pages: list[PageContent] = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")

        # Clean up common PDF artifacts
        text = _clean_text(text)

        if not text.strip():
            continue

        has_formulas = bool(_FORMULA_RE.search(text))

        pages.append(PageContent(
            page_number=page_num + 1,
            text=text,
            has_formulas=has_formulas,
        ))

    total_pages = len(doc)
    doc.close()

    result = ExtractedBook(
        book_id=book_id,
        title=title,
        author=author,
        total_pages=total_pages,
        pages=pages,
    )

    logger.info(
        "  Extracted %d pages with text (of %d total), %d with formulas",
        len(pages),
        result.total_pages,
        sum(1 for p in pages if p.has_formulas),
    )

    return result


def _clean_text(text: str) -> str:
    """Clean common PDF extraction artifacts."""
    # Remove excessive whitespace but preserve paragraph structure
    text = re.sub(r"[ \t]+", " ", text)
    # Remove page numbers that appear alone on a line
    text = re.sub(r"^\s*\d{1,4}\s*$", "", text, flags=re.MULTILINE)
    # Remove common header/footer artifacts
    text = re.sub(r"^\s*©.*$", "", text, flags=re.MULTILINE)
    # Collapse more than 3 consecutive newlines
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def detect_chapters(extracted: ExtractedBook) -> list[dict]:
    """Detect chapter boundaries in extracted text.

    Returns list of {"chapter": int, "title": str, "start_page": int, "end_page": int}.
    """
    chapters: list[dict] = []
    chapter_re = re.compile(
        r"(?:CHAPTER|Chapter)\s+(\d+)[:\s]*(.+?)(?:\n|$)",
        re.IGNORECASE,
    )

    for page in extracted.pages:
        match = chapter_re.search(page.text[:500])  # Check beginning of page
        if match:
            ch_num = int(match.group(1))
            ch_title = match.group(2).strip()
            chapters.append({
                "chapter": ch_num,
                "title": ch_title,
                "start_page": page.page_number,
                "end_page": 0,  # filled in below
            })

    # Fill end_page values
    for i in range(len(chapters) - 1):
        chapters[i]["end_page"] = chapters[i + 1]["start_page"] - 1
    if chapters:
        chapters[-1]["end_page"] = extracted.total_pages

    return chapters

"""
Text chunking for Indian Legal Agentic RAG.

Implements various chunking strategies optimized for legal documents.
"""

import re
from pathlib import Path
from typing import Any
from dataclasses import dataclass
from abc import ABC, abstractmethod

import pandas as pd

from ..logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""
    text: str
    chunk_id: str
    source_id: str
    source_type: str  # "statute", "precedent", "qa"
    metadata: dict[str, Any]
    start_char: int = 0
    end_char: int = 0


class BaseChunker(ABC):
    """Abstract base class for chunkers."""

    @abstractmethod
    def chunk(self, text: str, source_id: str, source_type: str, metadata: dict[str, Any]) -> list[Chunk]:
        """Chunk text into pieces."""
        pass


class FixedSizeChunker(BaseChunker):
    """Fixed-size chunking with overlap."""

    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, source_id: str, source_type: str, metadata: dict[str, Any]) -> list[Chunk]:
        chunks = []
        start = 0
        chunk_num = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end]

            # Try to break at sentence boundary if not at end
            if end < len(text):
                last_period = chunk_text.rfind(". ")
                last_newline = chunk_text.rfind("\n")
                break_point = max(last_period, last_newline)
                if break_point > self.chunk_size // 2:
                    end = start + break_point + 1
                    chunk_text = text[start:end]

            chunk = Chunk(
                text=chunk_text.strip(),
                chunk_id=f"{source_id}_chunk_{chunk_num}",
                source_id=source_id,
                source_type=source_type,
                metadata={**metadata, "chunk_index": chunk_num, "chunk_start": start, "chunk_end": end},
                start_char=start,
                end_char=end,
            )
            chunks.append(chunk)

            start = end - self.overlap
            chunk_num += 1

        return chunks


class LegalDocumentChunker(BaseChunker):
    """Legal document-aware chunking that respects sections, articles, paragraphs."""

    # Patterns for legal document structure
    SECTION_PATTERN = re.compile(r"^\s*(?:Section|Sec\.?|S\.)\s+\d+[A-Z]?\b", re.MULTILINE | re.IGNORECASE)
    ARTICLE_PATTERN = re.compile(r"^\s*(?:Article|Art\.?)\s+\d+[A-Z]?\b", re.MULTILINE | re.IGNORECASE)
    PARAGRAPH_PATTERN = re.compile(r"^\s*\d+\.\s+", re.MULTILINE)
    CLAUSE_PATTERN = re.compile(r"^\s*\([a-z]\)\s+", re.MULTILINE)

    def __init__(self, max_chunk_size: int = 1024, min_chunk_size: int = 100, overlap: int = 50):
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap = overlap

    def _find_boundaries(self, text: str) -> list[int]:
        """Find natural boundaries in legal text."""
        boundaries = [0]

        # Find section boundaries
        for match in self.SECTION_PATTERN.finditer(text):
            boundaries.append(match.start())

        # Find article boundaries
        for match in self.ARTICLE_PATTERN.finditer(text):
            boundaries.append(match.start())

        # Find paragraph boundaries
        for match in self.PARAGRAPH_PATTERN.finditer(text):
            boundaries.append(match.start())

        # Find clause boundaries
        for match in self.CLAUSE_PATTERN.finditer(text):
            boundaries.append(match.start())

        # Add end
        boundaries.append(len(text))

        # Sort and deduplicate
        boundaries = sorted(set(boundaries))
        return boundaries

    def _create_chunks_from_boundaries(self, text: str, boundaries: list[int],
                                        source_id: str, source_type: str, metadata: dict[str, Any]) -> list[Chunk]:
        """Create chunks from boundaries, respecting size limits."""
        chunks = []
        chunk_num = 0

        i = 0
        while i < len(boundaries) - 1:
            start = boundaries[i]
            end = boundaries[i + 1]

            # If segment is too large, split it
            if end - start > self.max_chunk_size:
                # Recursively split large segment
                sub_text = text[start:end]
                sub_chunks = self._split_large_segment(sub_text, source_id, source_type, metadata, chunk_num, start)
                chunks.extend(sub_chunks)
                chunk_num += len(sub_chunks)
            else:
                # Check if we can merge with next segment
                merged_end = end
                j = i + 1
                while j < len(boundaries) - 1 and boundaries[j + 1] - start <= self.max_chunk_size:
                    merged_end = boundaries[j + 1]
                    j += 1

                chunk_text = text[start:merged_end].strip()
                if len(chunk_text) >= self.min_chunk_size:
                    chunk = Chunk(
                        text=chunk_text,
                        chunk_id=f"{source_id}_chunk_{chunk_num}",
                        source_id=source_id,
                        source_type=source_type,
                        metadata={**metadata, "chunk_index": chunk_num, "chunk_start": start, "chunk_end": merged_end},
                        start_char=start,
                        end_char=merged_end,
                    )
                    chunks.append(chunk)
                    chunk_num += 1

                i = j
            i += 1

        return chunks

    def _split_large_segment(self, text: str, source_id: str, source_type: str,
                              metadata: dict[str, Any], base_chunk_num: int, base_offset: int) -> list[Chunk]:
        """Split a large segment using fixed-size chunking."""
        chunks = []
        chunker = FixedSizeChunker(self.max_chunk_size, self.overlap)
        sub_chunks = chunker.chunk(text, source_id, source_type, metadata)

        for i, chunk in enumerate(sub_chunks):
            chunk.chunk_id = f"{source_id}_chunk_{base_chunk_num + i}"
            chunk.metadata["chunk_index"] = base_chunk_num + i
            chunk.start_char += base_offset
            chunk.end_char += base_offset
            chunks.append(chunk)

        return chunks

    def chunk(self, text: str, source_id: str, source_type: str, metadata: dict[str, Any]) -> list[Chunk]:
        """Chunk legal document respecting structure."""
        if not text or not text.strip():
            return []

        boundaries = self._find_boundaries(text)

        # If no boundaries found, fall back to fixed-size chunking
        if len(boundaries) <= 1:
            chunker = FixedSizeChunker(self.max_chunk_size, self.overlap)
            return chunker.chunk(text, source_id, source_type, metadata)

        return self._create_chunks_from_boundaries(text, boundaries, source_id, source_type, metadata)


class QAChunker(BaseChunker):
    """Chunker for QA datasets - keeps question-answer pairs together."""

    def __init__(self, max_chunk_size: int = 1024):
        self.max_chunk_size = max_chunk_size

    def chunk(self, text: str, source_id: str, source_type: str, metadata: dict[str, Any]) -> list[Chunk]:
        """For QA, the text is already a QA pair - return as single chunk if small enough."""
        if len(text) <= self.max_chunk_size:
            return [Chunk(
                text=text,
                chunk_id=f"{source_id}_chunk_0",
                source_id=source_id,
                source_type=source_type,
                metadata={**metadata, "chunk_index": 0},
                start_char=0,
                end_char=len(text),
            )]

        # If too large, split by sentences
        chunker = FixedSizeChunker(self.max_chunk_size, 50)
        return chunker.chunk(text, source_id, source_type, metadata)


def get_chunker(source_type: str, **kwargs) -> BaseChunker:
    """Factory function to get appropriate chunker for source type."""
    chunkers = {
        "statute": LegalDocumentChunker,
        "precedent": LegalDocumentChunker,
        "qa": QAChunker,
        "case": LegalDocumentChunker,
    }

    chunker_class = chunkers.get(source_type, FixedSizeChunker)
    return chunker_class(**kwargs)


def chunk_dataset(df: pd.DataFrame, source_type: str, text_column: str,
                  id_column: str, **chunker_kwargs) -> pd.DataFrame:
    """Chunk an entire dataset."""
    logger.info("chunking_dataset", source_type=source_type, records=len(df))

    chunker = get_chunker(source_type, **chunker_kwargs)
    all_chunks = []

    for _, row in df.iterrows():
        text = row.get(text_column, "")
        source_id = str(row.get(id_column, ""))
        metadata = {col: row[col] for col in df.columns if col not in [text_column, id_column]}

        chunks = chunker.chunk(text, source_id, source_type, metadata)
        for chunk in chunks:
            chunk_data = {
                "chunk_id": chunk.chunk_id,
                "source_id": chunk.source_id,
                "source_type": chunk.source_type,
                "text": chunk.text,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                **chunk.metadata,
            }
            all_chunks.append(chunk_data)

    chunks_df = pd.DataFrame(all_chunks)
    logger.info("chunking_complete", source_type=source_type, chunks=len(chunks_df))
    return chunks_df
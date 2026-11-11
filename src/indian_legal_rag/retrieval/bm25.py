"""
BM25 lexical retrieval for Indian Legal Agentic RAG.

Implements BM25 ranking with support for multiple fields and metadata filtering.
"""

import pickle
from pathlib import Path
from typing import Any
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from ..logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class BM25Result:
    """Result from BM25 retrieval."""
    doc_id: str
    score: float
    text: str
    metadata: dict[str, Any]
    source_type: str


class BM25Retriever:
    """BM25-based lexical retriever."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ):
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.index: BM25Okapi | None = None
        self.documents: list[dict[str, Any]] = []
        self.doc_ids: list[str] = []
        self.texts: list[str] = []

    def build_index(self, documents: list[dict[str, Any]], text_field: str = "text", id_field: str = "chunk_id") -> None:
        """Build BM25 index from documents."""
        logger.info("building_bm25_index", num_docs=len(documents))

        self.documents = documents
        self.doc_ids = [doc.get(id_field, f"doc_{i}") for i, doc in enumerate(documents)]
        self.texts = [doc.get(text_field, "") for doc in documents]

        # Tokenize for BM25
        tokenized_corpus = [self._tokenize(text) for text in self.texts]

        self.index = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b, epsilon=self.epsilon)
        logger.info("bm25_index_built", num_docs=len(documents))

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace tokenization."""
        if not text:
            return []
        return text.lower().split()

    def search(self, query: str, top_k: int = 10, filter_metadata: dict[str, Any] | None = None) -> list[BM25Result]:
        """Search the index."""
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        scores = self.index.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k * 3]  # Get more for filtering

        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue

            doc = self.documents[idx]
            metadata = {k: v for k, v in doc.items() if k not in ["text", "chunk_id"]}

            # Apply metadata filter
            if filter_metadata and not self._matches_filter(metadata, filter_metadata):
                continue

            result = BM25Result(
                doc_id=self.doc_ids[idx],
                score=float(scores[idx]),
                text=self.texts[idx],
                metadata=metadata,
                source_type=doc.get("source_type", "unknown"),
            )
            results.append(result)

            if len(results) >= top_k:
                break

        return results

    def _matches_filter(self, metadata: dict[str, Any], filter_metadata: dict[str, Any]) -> bool:
        """Check if document metadata matches filter."""
        for key, value in filter_metadata.items():
            if key not in metadata:
                return False
            if isinstance(value, list):
                if metadata[key] not in value:
                    return False
            elif metadata[key] != value:
                return False
        return True

    def save(self, index_path: Path, metadata_path: Path) -> None:
        """Save index and metadata to disk."""
        index_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)

        # Save BM25 index
        with open(index_path, "wb") as f:
            pickle.dump(self.index, f)

        # Save documents and metadata
        metadata_df = pd.DataFrame(self.documents)
        metadata_df.to_parquet(metadata_path, index=False)

        logger.info("bm25_index_saved", index_path=str(index_path), metadata_path=str(metadata_path))

    def load(self, index_path: Path, metadata_path: Path) -> None:
        """Load index and metadata from disk."""
        with open(index_path, "rb") as f:
            self.index = pickle.load(f)

        metadata_df = pd.read_parquet(metadata_path)
        self.documents = metadata_df.to_dict("records")
        self.doc_ids = [doc.get("chunk_id", f"doc_{i}") for i, doc in enumerate(self.documents)]
        self.texts = [doc.get("text", "") for doc in self.documents]

        logger.info("bm25_index_loaded", num_docs=len(self.documents))

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """Get full document by ID."""
        for i, doc_id_val in enumerate(self.doc_ids):
            if doc_id_val == doc_id:
                return self.documents[i]
        return None


class MultiFieldBM25Retriever:
    """BM25 retriever with multiple field support."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        field_weights: dict[str, float] | None = None,
    ):
        self.k1 = k1
        self.b = b
        self.field_weights = field_weights or {"text": 1.0}
        self.retrievers: dict[str, BM25Retriever] = {}
        self.documents: list[dict[str, Any]] = []
        self.doc_ids: list[str] = []

    def build_index(
        self,
        documents: list[dict[str, Any]],
        text_fields: list[str] = ["text"],
        id_field: str = "chunk_id",
    ) -> None:
        """Build multi-field BM25 index."""
        logger.info("building_multi_field_bm25", num_docs=len(documents), fields=text_fields)

        self.documents = documents
        self.doc_ids = [doc.get(id_field, f"doc_{i}") for i, doc in enumerate(documents)]

        for field in text_fields:
            weight = self.field_weights.get(field, 1.0)
            retriever = BM25Retriever(k1=self.k1, b=self.b)
            # Create modified documents with field as text
            field_docs = []
            for doc in documents:
                field_doc = doc.copy()
                field_doc["text"] = doc.get(field, "")
                field_docs.append(field_doc)
            retriever.build_index(field_docs, text_field="text", id_field=id_field)
            self.retrievers[field] = retriever

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[BM25Result]:
        """Search across all fields and combine scores."""
        if not self.retrievers:
            raise ValueError("Index not built. Call build_index() first.")

        # Search each field
        field_results = {}
        for field, retriever in self.retrievers.items():
            weight = self.field_weights.get(field, 1.0)
            results = retriever.search(query, top_k=top_k * 2, filter_metadata=filter_metadata)
            for r in results:
                r.score *= weight
            field_results[field] = results

        # Combine scores by doc_id
        combined_scores: dict[str, BM25Result] = {}
        for field, results in field_results.items():
            for result in results:
                if result.doc_id in combined_scores:
                    combined_scores[result.doc_id].score += result.score
                else:
                    combined_scores[result.doc_id] = result

        # Sort and return top-k
        sorted_results = sorted(combined_scores.values(), key=lambda r: r.score, reverse=True)
        return sorted_results[:top_k]

    def save(self, base_path: Path) -> None:
        """Save all field indexes."""
        base_path.mkdir(parents=True, exist_ok=True)
        for field, retriever in self.retrievers.items():
            retriever.save(
                base_path / f"bm25_{field}.pkl",
                base_path / f"metadata_{field}.parquet",
            )

    def load(self, base_path: Path, fields: list[str]) -> None:
        """Load all field indexes."""
        for field in fields:
            retriever = BM25Retriever(k1=self.k1, b=self.b)
            retriever.load(
                base_path / f"bm25_{field}.pkl",
                base_path / f"metadata_{field}.parquet",
            )
            self.retrievers[field] = retriever

        # Restore documents from first field
        if fields:
            first_retriever = self.retrievers[fields[0]]
            self.documents = first_retriever.documents
            self.doc_ids = first_retriever.doc_ids
"""
Index manager for Indian Legal Agentic RAG.

Manages building, loading, and coordinating BM25 and semantic indexes.
"""

from pathlib import Path
from typing import Any
from dataclasses import dataclass

import pandas as pd

from ..config import get_settings
from ..logging_config import get_logger
from .bm25 import BM25Retriever, MultiFieldBM25Retriever
from .semantic import SemanticRetriever
from .fusion import RankFuser, FusionResult

logger = get_logger(__name__)


@dataclass
class SearchResult:
    """Unified search result."""
    doc_id: str
    score: float
    text: str
    metadata: dict[str, Any]
    source_type: str
    retrieval_method: str  # "bm25", "semantic", "fused"
    source_scores: dict[str, float] | None = None


class IndexManager:
    """Manages all retrieval indexes."""

    def __init__(self, config_path: Path | None = None):
        self.settings = get_settings()
        self.index_dir = self.settings.paths.index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)

        # Retrievers
        self.bm25_retriever: BM25Retriever | None = None
        self.semantic_retriever: SemanticRetriever | None = None
        self.fuser: RankFuser | None = None

        # Load config
        self.retrieval_config = self._load_retrieval_config()

    def _load_retrieval_config(self) -> dict[str, Any]:
        """Load retrieval configuration."""
        # This would normally load from config/retrieval.yaml
        return {
            "bm25": self.settings.retrieval.__dict__ if hasattr(self.settings, 'retrieval') else {},
            "semantic": {},
            "fusion": {
                "method": "rrf",
                "rrf_k": 60,
                "weights": [0.5, 0.5],
            },
        }

    def build_indexes(self, processed_data_dir: Path) -> None:
        """Build all indexes from processed data."""
        logger.info("building_all_indexes", data_dir=str(processed_data_dir))

        # Load all chunked data
        all_documents = []
        for parquet_file in processed_data_dir.glob("*.parquet"):
            df = pd.read_parquet(parquet_file)
            documents = df.to_dict("records")
            all_documents.extend(documents)
            logger.info("loaded_documents", file=parquet_file.name, count=len(documents))

        if not all_documents:
            logger.warning("no_documents_found", data_dir=str(processed_data_dir))
            return

        # Build BM25 index
        self._build_bm25_index(all_documents)

        # Build semantic index
        self._build_semantic_index(all_documents)

        # Initialize fuser
        self.fuser = RankFuser(
            method=self.retrieval_config["fusion"].get("method", "rrf"),
            rrf_k=self.retrieval_config["fusion"].get("rrf_k", 60),
            weights=self.retrieval_config["fusion"].get("weights", [0.5, 0.5]),
        )

        logger.info("all_indexes_built")

    def _build_bm25_index(self, documents: list[dict[str, Any]]) -> None:
        """Build BM25 index."""
        bm25_config = self.retrieval_config.get("bm25", {})
        self.bm25_retriever = BM25Retriever(
            k1=bm25_config.get("k1", 1.5),
            b=bm25_config.get("b", 0.75),
            epsilon=bm25_config.get("epsilon", 0.25),
        )
        self.bm25_retriever.build_index(documents)

        # Save
        self.bm25_retriever.save(
            self.index_dir / "bm25_index.pkl",
            self.index_dir / "bm25_metadata.parquet",
        )

    def _build_semantic_index(self, documents: list[dict[str, Any]]) -> None:
        """Build semantic index."""
        semantic_config = self.retrieval_config.get("semantic", {})
        embedding_config = self.settings.embedding.__dict__ if hasattr(self.settings, 'embedding') else {}

        self.semantic_retriever = SemanticRetriever(
            model_name=embedding_config.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"),
            device=embedding_config.get("device", "cpu"),
            index_type=semantic_config.get("index_type", "flat"),
            normalize_embeddings=embedding_config.get("normalize_embeddings", True),
            batch_size=embedding_config.get("batch_size", 32),
        )
        self.semantic_retriever.build_index(
            documents,
            index_params={
                "nlist": semantic_config.get("nlist", 100),
                "m": semantic_config.get("m", 16),
                "ef_construction": semantic_config.get("ef_construction", 200),
                "ef_search": semantic_config.get("ef_search", 64),
            },
        )

        # Save
        self.semantic_retriever.save(
            self.index_dir / "faiss_index",
            self.index_dir / "semantic_metadata.parquet",
        )

    def load_indexes(self) -> bool:
        """Load all indexes from disk."""
        logger.info("loading_indexes", index_dir=str(self.index_dir))

        bm25_index_path = self.index_dir / "bm25_index.pkl"
        bm25_meta_path = self.index_dir / "bm25_metadata.parquet"
        faiss_index_path = self.index_dir / "faiss_index"
        faiss_meta_path = self.index_dir / "semantic_metadata.parquet"

        success = True

        if bm25_index_path.exists() and bm25_meta_path.exists():
            try:
                bm25_config = self.retrieval_config.get("bm25", {})
                self.bm25_retriever = BM25Retriever(
                    k1=bm25_config.get("k1", 1.5),
                    b=bm25_config.get("b", 0.75),
                )
                self.bm25_retriever.load(bm25_index_path, bm25_meta_path)
                logger.info("bm25_loaded", docs=len(self.bm25_retriever.documents))
            except Exception as e:
                logger.error("bm25_load_failed", error=str(e))
                success = False
        else:
            logger.warning("bm25_index_not_found")
            success = False

        if faiss_index_path.exists() and faiss_meta_path.exists():
            try:
                self.semantic_retriever = SemanticRetriever()
                self.semantic_retriever.load(faiss_index_path, faiss_meta_path)
                logger.info("semantic_loaded", docs=len(self.semantic_retriever.documents))
            except Exception as e:
                logger.error("semantic_load_failed", error=str(e))
                success = False
        else:
            logger.warning("semantic_index_not_found")
            success = False

        if self.bm25_retriever and self.semantic_retriever:
            self.fuser = RankFuser(
                method=self.retrieval_config["fusion"].get("method", "rrf"),
                rrf_k=self.retrieval_config["fusion"].get("rrf_k", 60),
                weights=self.retrieval_config["fusion"].get("weights", [0.5, 0.5]),
            )

        return success

    def search(
        self,
        query: str,
        top_k: int = 10,
        method: str = "fused",  # bm25, semantic, fused
        filter_metadata: dict[str, Any] | None = None,
        source_types: list[str] | None = None,
    ) -> list[SearchResult]:
        """Search using specified method."""
        if method == "bm25":
            return self._search_bm25(query, top_k, filter_metadata, source_types)
        elif method == "semantic":
            return self._search_semantic(query, top_k, filter_metadata, source_types)
        elif method == "fused":
            return self._search_fused(query, top_k, filter_metadata, source_types)
        else:
            raise ValueError(f"Unknown search method: {method}")

    def _search_bm25(
        self,
        query: str,
        top_k: int,
        filter_metadata: dict[str, Any] | None,
        source_types: list[str] | None,
    ) -> list[SearchResult]:
        """Search using BM25 only."""
        if not self.bm25_retriever:
            raise ValueError("BM25 index not loaded")

        # Add source type filter
        if source_types:
            filter_metadata = filter_metadata or {}
            filter_metadata["source_type"] = source_types

        results = self.bm25_retriever.search(query, top_k, filter_metadata)
        return [
            SearchResult(
                doc_id=r.doc_id,
                score=r.score,
                text=r.text,
                metadata=r.metadata,
                source_type=r.source_type,
                retrieval_method="bm25",
            )
            for r in results
        ]

    def _search_semantic(
        self,
        query: str,
        top_k: int,
        filter_metadata: dict[str, Any] | None,
        source_types: list[str] | None,
    ) -> list[SearchResult]:
        """Search using semantic only."""
        if not self.semantic_retriever:
            raise ValueError("Semantic index not loaded")

        if source_types:
            filter_metadata = filter_metadata or {}
            filter_metadata["source_type"] = source_types

        results = self.semantic_retriever.search(query, top_k, filter_metadata)
        return [
            SearchResult(
                doc_id=r.doc_id,
                score=r.score,
                text=r.text,
                metadata=r.metadata,
                source_type=r.source_type,
                retrieval_method="semantic",
            )
            for r in results
        ]

    def _search_fused(
        self,
        query: str,
        top_k: int,
        filter_metadata: dict[str, Any] | None,
        source_types: list[str] | None,
    ) -> list[SearchResult]:
        """Search using fused BM25 + semantic."""
        if not self.bm25_retriever or not self.semantic_retriever or not self.fuser:
            raise ValueError("Indexes not fully loaded")

        if source_types:
            filter_metadata = filter_metadata or {}
            filter_metadata["source_type"] = source_types

        bm25_results = self.bm25_retriever.search(query, top_k * 2, filter_metadata)
        semantic_results = self.semantic_retriever.search(query, top_k * 2, filter_metadata)

        fused = self.fuser.fuse([bm25_results, semantic_results])

        return [
            SearchResult(
                doc_id=r.doc_id,
                score=r.score,
                text=r.text,
                metadata=r.metadata,
                source_type=r.source_type,
                retrieval_method="fused",
                source_scores=r.source_scores,
            )
            for r in fused[:top_k]
        ]

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """Get full document by ID from any index."""
        if self.bm25_retriever:
            doc = self.bm25_retriever.get_document(doc_id)
            if doc:
                return doc
        if self.semantic_retriever:
            return self.semantic_retriever.get_document(doc_id)
        return None

    def get_stats(self) -> dict[str, Any]:
        """Get index statistics."""
        stats = {}
        if self.bm25_retriever:
            stats["bm25"] = {
                "num_documents": len(self.bm25_retriever.documents),
                "k1": self.bm25_retriever.k1,
                "b": self.bm25_retriever.b,
            }
        if self.semantic_retriever:
            stats["semantic"] = {
                "num_documents": len(self.semantic_retriever.documents),
                "model": self.semantic_retriever.model_name,
                "index_type": self.semantic_retriever.index_type,
                "dimension": self.semantic_retriever.embedding_dim,
            }
        return stats
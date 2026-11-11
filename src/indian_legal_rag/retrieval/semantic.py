"""
Semantic vector retrieval for Indian Legal Agentic RAG.

Uses sentence-transformers for embeddings and FAISS for vector search.
"""

import pickle
from pathlib import Path
from typing import Any
from dataclasses import dataclass

import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

from ..logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class SemanticResult:
    """Result from semantic retrieval."""
    doc_id: str
    score: float
    text: str
    metadata: dict[str, Any]
    source_type: str


class SemanticRetriever:
    """Semantic vector retriever using FAISS."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        index_type: str = "flat",  # flat, ivf, hnsw
        normalize_embeddings: bool = True,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.device = device
        self.index_type = index_type
        self.normalize_embeddings = normalize_embeddings
        self.batch_size = batch_size

        self.model: SentenceTransformer | None = None
        self.index: faiss.Index | None = None
        self.documents: list[dict[str, Any]] = []
        self.doc_ids: list[str] = []
        self.texts: list[str] = []
        self.embedding_dim: int | None = None

    def _load_model(self) -> None:
        """Load the embedding model."""
        if self.model is None:
            logger.info("loading_embedding_model", model=self.model_name, device=self.device)
            self.model = SentenceTransformer(self.model_name, device=self.device)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()

    def build_index(
        self,
        documents: list[dict[str, Any]],
        text_field: str = "text",
        id_field: str = "chunk_id",
        index_params: dict[str, Any] | None = None,
    ) -> None:
        """Build FAISS index from documents."""
        self._load_model()

        self.documents = documents
        self.doc_ids = [doc.get(id_field, f"doc_{i}") for i, doc in enumerate(documents)]
        self.texts = [doc.get(text_field, "") for doc in documents]

        logger.info("encoding_documents", num_docs=len(documents))
        embeddings = self.model.encode(
            self.texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=self.normalize_embeddings,
        )

        # Create FAISS index
        self.index = self._create_index(embeddings.shape[1], index_params or {})

        if self.normalize_embeddings:
            # For cosine similarity with inner product
            faiss.normalize_L2(embeddings)
            self.index.add(embeddings.astype(np.float32))
        else:
            # For L2 distance
            self.index.add(embeddings.astype(np.float32))

        logger.info("semantic_index_built", num_docs=len(documents), dim=embeddings.shape[1])

    def _create_index(self, dim: int, params: dict[str, Any]) -> faiss.Index:
        """Create FAISS index based on type."""
        if self.index_type == "flat":
            return faiss.IndexFlatIP(dim) if self.normalize_embeddings else faiss.IndexFlatL2(dim)

        elif self.index_type == "ivf":
            nlist = params.get("nlist", 100)
            quantizer = faiss.IndexFlatIP(dim) if self.normalize_embeddings else faiss.IndexFlatL2(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT if self.normalize_embeddings else faiss.METRIC_L2)
            return index

        elif self.index_type == "hnsw":
            m = params.get("m", 16)
            index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT if self.normalize_embeddings else faiss.METRIC_L2)
            index.hnsw.efConstruction = params.get("ef_construction", 200)
            index.hnsw.efSearch = params.get("ef_search", 64)
            return index

        else:
            raise ValueError(f"Unknown index type: {self.index_type}")

    def _train_ivf_if_needed(self, embeddings: np.ndarray) -> None:
        """Train IVF index if needed."""
        if self.index_type == "ivf" and not self.index.is_trained:
            logger.info("training_ivf_index")
            self.index.train(embeddings.astype(np.float32))

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[SemanticResult]:
        """Search the index."""
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")

        self._load_model()

        # Encode query
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=self.normalize_embeddings,
        ).astype(np.float32)

        # Search - get more for filtering
        search_k = min(top_k * 5, len(self.documents))
        scores, indices = self.index.search(query_embedding, search_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            doc = self.documents[idx]
            metadata = {k: v for k, v in doc.items() if k not in ["text", "chunk_id"]}

            # Apply metadata filter
            if filter_metadata and not self._matches_filter(metadata, filter_metadata):
                continue

            result = SemanticResult(
                doc_id=self.doc_ids[idx],
                score=float(score),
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

    def save(self, index_path: Path, metadata_path: Path, model_path: Path | None = None) -> None:
        """Save index, metadata, and optionally model."""
        index_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, str(index_path))

        # Save documents and metadata
        metadata_df = pd.DataFrame(self.documents)
        metadata_df.to_parquet(metadata_path, index=False)

        # Save model info
        model_info = {
            "model_name": self.model_name,
            "device": self.device,
            "index_type": self.index_type,
            "normalize_embeddings": self.normalize_embeddings,
            "embedding_dim": self.embedding_dim,
        }
        with open(index_path.with_suffix(".meta.json"), "w") as f:
            import json
            json.dump(model_info, f)

        logger.info("semantic_index_saved", index_path=str(index_path), metadata_path=str(metadata_path))

    def load(self, index_path: Path, metadata_path: Path) -> None:
        """Load index and metadata from disk."""
        # Load FAISS index
        self.index = faiss.read_index(str(index_path))

        # Load metadata
        metadata_df = pd.read_parquet(metadata_path)
        self.documents = metadata_df.to_dict("records")
        self.doc_ids = [doc.get("chunk_id", f"doc_{i}") for i, doc in enumerate(self.documents)]
        self.texts = [doc.get("text", "") for doc in self.documents]

        # Load model info
        meta_path = index_path.with_suffix(".meta.json")
        if meta_path.exists():
            import json
            with open(meta_path) as f:
                model_info = json.load(f)
            self.model_name = model_info.get("model_name", self.model_name)
            self.device = model_info.get("device", self.device)
            self.index_type = model_info.get("index_type", self.index_type)
            self.normalize_embeddings = model_info.get("normalize_embeddings", self.normalize_embeddings)
            self.embedding_dim = model_info.get("embedding_dim", self.embedding_dim)

        logger.info("semantic_index_loaded", num_docs=len(self.documents))

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """Get full document by ID."""
        for i, doc_id_val in enumerate(self.doc_ids):
            if doc_id_val == doc_id:
                return self.documents[i]
        return None

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        """Encode multiple queries."""
        self._load_model()
        return self.model.encode(
            queries,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
        )
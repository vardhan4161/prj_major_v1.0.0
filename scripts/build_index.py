#!/usr/bin/env python
"""
Build BM25 and FAISS indexes for Indian Legal Agentic RAG.

Loads chunked knowledge documents, builds lexical (BM25) and semantic (FAISS) indexes,
and saves them with metadata for retrieval.
"""

import sys
import json
import pickle
from pathlib import Path
from typing import Any
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
import faiss
from sentence_transformers import SentenceTransformer

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from indian_legal_rag.config import get_settings
from indian_legal_rag.logging_config import configure_logging, get_logger

logger = get_logger(__name__)


@dataclass
class IndexMetadata:
    """Metadata for saved indexes."""
    created_at: str
    total_documents: int
    bm25_config: dict[str, Any]
    faiss_config: dict[str, Any]
    embedding_model: str
    document_ids: list[str]
    source_datasets: list[str]


class BM25Index:
    """BM25 lexical index wrapper."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.bm25: BM25Okapi | None = None
        self.document_ids: list[str] = []
        self.documents: list[dict[str, Any]] = []  # Store metadata for each doc

    def build(self, texts: list[str], document_ids: list[str], metadata: list[dict[str, Any]]):
        """Build BM25 index from texts."""
        logger.info("building_bm25_index", num_docs=len(texts))

        # Tokenize texts (simple whitespace tokenization)
        tokenized_corpus = [text.split() for text in texts]

        self.bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
        self.document_ids = document_ids
        self.documents = metadata

        logger.info("bm25_index_built", num_docs=len(self.document_ids))

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        """Search BM25 index."""
        if self.bm25 is None:
            raise ValueError("BM25 index not built")

        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] > 0:
                results.append({
                    "doc_id": self.document_ids[idx],
                    "rank": rank + 1,
                    "score": float(scores[idx]),
                    "text": self.documents[idx].get("text", ""),
                    "metadata": {k: v for k, v in self.documents[idx].items() if k != "text"}
                })

        return results

    def save(self, path: Path):
        """Save BM25 index to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save BM25 model and metadata separately
        with open(path, "wb") as f:
            pickle.dump({
                "bm25": self.bm25,
                "document_ids": self.document_ids,
                "documents": self.documents,
                "k1": self.k1,
                "b": self.b,
            }, f)

        logger.info("bm25_index_saved", path=str(path))

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        """Load BM25 index from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)

        index = cls(k1=data["k1"], b=data["b"])
        index.bm25 = data["bm25"]
        index.document_ids = data["document_ids"]
        index.documents = data["documents"]

        logger.info("bm25_index_loaded", path=str(path), num_docs=len(index.document_ids))
        return index


class FAISSIndex:
    """FAISS semantic index wrapper."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings

        self.model: SentenceTransformer | None = None
        self.index: faiss.IndexFlatIP | None = None
        self.document_ids: list[str] = []
        self.documents: list[dict[str, Any]] = []
        self.dimension: int | None = None

    def _load_model(self):
        """Load sentence transformer model."""
        if self.model is None:
            logger.info("loading_embedding_model", model=self.model_name)
            self.model = SentenceTransformer(self.model_name, device=self.device)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info("embedding_model_loaded", dimension=self.dimension)

    def build(self, texts: list[str], document_ids: list[str], metadata: list[dict[str, Any]]):
        """Build FAISS index from texts."""
        self._load_model()

        logger.info("building_faiss_index", num_docs=len(texts), dimension=self.dimension)

        # Generate embeddings
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

        # Create FAISS index (Inner Product for cosine similarity with normalized vectors)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings.astype(np.float32))

        self.document_ids = document_ids
        self.documents = metadata

        logger.info("faiss_index_built", num_docs=len(self.document_ids), index_size=self.index.ntotal)

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        """Search FAISS index."""
        if self.index is None or self.model is None:
            raise ValueError("FAISS index not built")

        # Encode query
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        ).astype(np.float32)

        # Search
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx != -1 and score > 0:
                results.append({
                    "doc_id": self.document_ids[idx],
                    "rank": rank + 1,
                    "score": float(score),
                    "text": self.documents[idx].get("text", ""),
                    "metadata": {k: v for k, v in self.documents[idx].items() if k != "text"}
                })

        return results

    def save(self, path: Path):
        """Save FAISS index and metadata to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, str(path.with_suffix(".faiss")))

        # Save metadata
        metadata = {
            "document_ids": self.document_ids,
            "documents": self.documents,
            "model_name": self.model_name,
            "device": self.device,
            "batch_size": self.batch_size,
            "normalize_embeddings": self.normalize_embeddings,
            "dimension": self.dimension,
        }
        with open(path.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        logger.info("faiss_index_saved", path=str(path), num_docs=len(self.document_ids))

    @classmethod
    def load(cls, path: Path) -> "FAISSIndex":
        """Load FAISS index from disk."""
        # Load metadata
        with open(path.with_suffix(".meta.json"), "r", encoding="utf-8") as f:
            metadata = json.load(f)

        index = cls(
            model_name=metadata["model_name"],
            device=metadata["device"],
            batch_size=metadata["batch_size"],
            normalize_embeddings=metadata["normalize_embeddings"],
        )

        # Load FAISS index
        index.index = faiss.read_index(str(path.with_suffix(".faiss")))
        index.document_ids = metadata["document_ids"]
        index.documents = metadata["documents"]
        index.dimension = metadata["dimension"]
        index._load_model()

        logger.info("faiss_index_loaded", path=str(path), num_docs=len(index.document_ids))
        return index


def load_statute_documents(processed_dir: Path) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """
    Load statute documents from chunked statute_candidates dataset.
    """
    texts = []
    document_ids = []
    metadata_list = []

    file_path = processed_dir / "statute_candidates_chunked.parquet"
    if not file_path.exists():
        logger.warning("dataset_not_found", dataset="statute_candidates_chunked", path=str(file_path))
        return texts, document_ids, metadata_list

    df = pd.read_parquet(file_path)
    logger.info("loading_statute_dataset", records=len(df))

    for idx, row in df.iterrows():
        text = row.get("text", "")
        if pd.isna(text) or not str(text).strip():
            continue

        source_id = row.get("source_row_id", idx)
        chunk_idx = row.get("chunk_index", 0)
        doc_id = f"statute_candidates_{source_id}_{chunk_idx}"

        meta = {col: row[col] for col in df.columns if col != "text"}
        for key, val in meta.items():
            if hasattr(val, "item"):
                meta[key] = val.item()
            elif isinstance(val, (np.integer, np.floating)):
                meta[key] = val.item()

        meta["source_dataset"] = "statute_candidates"
        meta["text"] = str(text)

        texts.append(str(text))
        document_ids.append(doc_id)
        metadata_list.append(meta)

    logger.info("statute_documents_loaded", total=len(texts))
    return texts, document_ids, metadata_list


def load_case_law_documents(processed_dir: Path) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """
    Load case law documents from chunked dev_queries dataset.
    """
    texts = []
    document_ids = []
    metadata_list = []

    file_path = processed_dir / "dev_queries_chunked.parquet"
    if not file_path.exists():
        logger.warning("dataset_not_found", dataset="dev_queries_chunked", path=str(file_path))
        return texts, document_ids, metadata_list

    df = pd.read_parquet(file_path)
    logger.info("loading_case_law_dataset", records=len(df))

    for idx, row in df.iterrows():
        text = row.get("text", "")
        if pd.isna(text) or not str(text).strip():
            continue

        source_id = row.get("source_row_id", idx)
        chunk_idx = row.get("chunk_index", 0)
        doc_id = f"dev_queries_{source_id}_{chunk_idx}"

        meta = {col: row[col] for col in df.columns if col != "text"}
        for key, val in meta.items():
            if hasattr(val, "item"):
                meta[key] = val.item()
            elif isinstance(val, (np.integer, np.floating)):
                meta[key] = val.item()

        meta["source_dataset"] = "dev_queries"
        meta["text"] = str(text)

        texts.append(str(text))
        document_ids.append(doc_id)
        metadata_list.append(meta)

    logger.info("case_law_documents_loaded", total=len(texts))
    return texts, document_ids, metadata_list


def reciprocal_rank_fusion(
    bm25_results: list[dict],
    faiss_results: list[dict],
    k: int = 60,
    top_k: int = 10
) -> list[dict[str, Any]]:
    """
    Combine BM25 and FAISS results using Reciprocal Rank Fusion (RRF).

    RRF score = sum(1 / (k + rank)) for each system
    """
    doc_scores = {}

    # Process BM25 results
    for result in bm25_results:
        doc_id = result["doc_id"]
        rank = result["rank"]
        if doc_id not in doc_scores:
            doc_scores[doc_id] = {"rrf_score": 0.0, "bm25_rank": None, "faiss_rank": None, "result": result}
        doc_scores[doc_id]["rrf_score"] += 1.0 / (k + rank)
        doc_scores[doc_id]["bm25_rank"] = rank
        doc_scores[doc_id]["result"] = result

    # Process FAISS results
    for result in faiss_results:
        doc_id = result["doc_id"]
        rank = result["rank"]
        if doc_id not in doc_scores:
            doc_scores[doc_id] = {"rrf_score": 0.0, "bm25_rank": None, "faiss_rank": None, "result": result}
        doc_scores[doc_id]["rrf_score"] += 1.0 / (k + rank)
        doc_scores[doc_id]["faiss_rank"] = rank
        # Prefer FAISS result for metadata if not already set
        if doc_scores[doc_id]["bm25_rank"] is None:
            doc_scores[doc_id]["result"] = result

    # Sort by RRF score
    sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1]["rrf_score"], reverse=True)

    # Format results
    results = []
    for rank, (doc_id, data) in enumerate(sorted_docs[:top_k]):
        result = data["result"].copy()
        result["rank"] = rank + 1
        result["rrf_score"] = data["rrf_score"]
        result["bm25_rank"] = data["bm25_rank"]
        result["faiss_rank"] = data["faiss_rank"]
        results.append(result)

    return results


def run_smoke_test(
    bm25_index: BM25Index,
    faiss_index: FAISSIndex,
    test_queries: list[str],
    top_k: int = 5,
    rrf_k: int = 60
):
    """Run retrieval smoke test on sample queries."""
    print("\n" + "=" * 80)
    print("RETRIEVAL SMOKE TEST")
    print("=" * 80)

    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"QUERY: {query}")
        print(f"{'='*80}")

        # BM25 search
        bm25_results = bm25_index.search(query, top_k=top_k)
        print(f"\n--- BM25 Results (top {top_k}) ---")
        for r in bm25_results:
            snippet = r["text"][:200].replace("\n", " ") + "..."
            print(f"  Rank {r['rank']:2d} | Score: {r['score']:.4f} | DocID: {r['doc_id']}")
            print(f"         Snippet: {snippet}")

        # FAISS search
        faiss_results = faiss_index.search(query, top_k=top_k)
        print(f"\n--- FAISS/Semantic Results (top {top_k}) ---")
        for r in faiss_results:
            snippet = r["text"][:200].replace("\n", " ") + "..."
            print(f"  Rank {r['rank']:2d} | Score: {r['score']:.4f} | DocID: {r['doc_id']}")
            print(f"         Snippet: {snippet}")

        # RRF Hybrid
        rrf_results = reciprocal_rank_fusion(bm25_results, faiss_results, k=rrf_k, top_k=top_k)
        print(f"\n--- RRF Hybrid Results (top {top_k}, k={rrf_k}) ---")
        for r in rrf_results:
            snippet = r["text"][:200].replace("\n", " ") + "..."
            bm25_r = r.get("bm25_rank", "N/A")
            faiss_r = r.get("faiss_rank", "N/A")
            print(f"  Rank {r['rank']:2d} | RRF: {r['rrf_score']:.4f} | BM25_rank: {bm25_r} | FAISS_rank: {faiss_r} | DocID: {r['doc_id']}")
            print(f"         Snippet: {snippet}")


def build_and_save_index(
    name: str,
    texts: list[str],
    document_ids: list[str],
    metadata: list[dict[str, Any]],
    index_dir: Path,
    settings,
) -> tuple[BM25Index, FAISSIndex, Path, Path]:
    """Build and save BM25 and FAISS indexes for a dataset."""
    logger.info("building_index", name=name, num_docs=len(texts))

    # Build BM25 index
    bm25_index = BM25Index(k1=1.5, b=0.75)
    bm25_index.build(texts, document_ids, metadata)

    # Build FAISS index
    faiss_index = FAISSIndex(
        model_name=settings.embedding.model_name,
        device=settings.embedding.device,
        batch_size=settings.embedding.batch_size,
        normalize_embeddings=settings.embedding.normalize_embeddings,
    )
    faiss_index.build(texts, document_ids, metadata)

    # Save indexes
    bm25_path = index_dir / f"bm25_{name}.pkl"
    faiss_path = index_dir / f"faiss_{name}"

    bm25_index.save(bm25_path)
    faiss_index.save(faiss_path)

    # Save metadata
    index_metadata = IndexMetadata(
        created_at=datetime.now(timezone.utc).isoformat(),
        total_documents=len(texts),
        bm25_config={"k1": 1.5, "b": 0.75},
        faiss_config={
            "model_name": settings.embedding.model_name,
            "device": settings.embedding.device,
            "batch_size": settings.embedding.batch_size,
            "normalize_embeddings": settings.embedding.normalize_embeddings,
        },
        embedding_model=settings.embedding.model_name,
        document_ids=document_ids,
        source_datasets=[name],
    )

    metadata_path = index_dir / f"index_metadata_{name}.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(asdict(index_metadata), f, ensure_ascii=False, indent=2)

    logger.info("index_saved", name=name, bm25_path=str(bm25_path), faiss_path=str(faiss_path))

    return bm25_index, faiss_index, bm25_path, faiss_path


def verify_index_load(name: str, bm25_path: Path, faiss_path: Path, document_ids: list[str]):
    """Verify save/load round-trip for an index."""
    logger.info("verifying_save_load_roundtrip", name=name)
    bm25_loaded = BM25Index.load(bm25_path)
    faiss_loaded = FAISSIndex.load(faiss_path)

    assert len(bm25_loaded.document_ids) == len(document_ids), f"BM25 {name} document count mismatch"
    assert len(faiss_loaded.document_ids) == len(document_ids), f"FAISS {name} document count mismatch"
    assert bm25_loaded.document_ids == document_ids, f"BM25 {name} document IDs mismatch"
    assert faiss_loaded.document_ids == document_ids, f"FAISS {name} document IDs mismatch"

    # Test search on loaded indexes
    test_query = "Section 171 Motor Vehicles Act interest"
    bm25_test = bm25_loaded.search(test_query, top_k=3)
    faiss_test = faiss_loaded.search(test_query, top_k=3)

    assert len(bm25_test) > 0, f"BM25 {name} search failed on loaded index"
    assert len(faiss_test) > 0, f"FAISS {name} search failed on loaded index"

    logger.info("save_load_verification_passed", name=name)


def run_smoke_test_separate(
    bm25_statute: BM25Index,
    faiss_statute: FAISSIndex,
    bm25_case: BM25Index,
    faiss_case: FAISSIndex,
    test_queries: list[str],
    top_k: int = 5,
    rrf_k: int = 60
):
    """Run retrieval smoke test on separate statute and case law indexes."""
    print("\n" + "=" * 80)
    print("RETRIEVAL SMOKE TEST (Separate Indexes)")
    print("=" * 80)

    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"QUERY: {query}")
        print(f"{'='*80}")

        # Statute index search
        print(f"\n--- STATUTE INDEX ---")
        bm25_s = bm25_statute.search(query, top_k=top_k)
        faiss_s = faiss_statute.search(query, top_k=top_k)
        rrf_s = reciprocal_rank_fusion(bm25_s, faiss_s, k=rrf_k, top_k=top_k)

        print(f"\n  BM25 Results (top {top_k}):")
        for r in bm25_s:
            snippet = r["text"][:200].replace("\n", " ") + "..."
            print(f"    Rank {r['rank']:2d} | Score: {r['score']:.4f} | DocID: {r['doc_id']}")
            print(f"         Snippet: {snippet}")

        print(f"\n  FAISS Results (top {top_k}):")
        for r in faiss_s:
            snippet = r["text"][:200].replace("\n", " ") + "..."
            print(f"    Rank {r['rank']:2d} | Score: {r['score']:.4f} | DocID: {r['doc_id']}")
            print(f"         Snippet: {snippet}")

        print(f"\n  RRF Hybrid Results (top {top_k}, k={rrf_k}):")
        for r in rrf_s:
            snippet = r["text"][:200].replace("\n", " ") + "..."
            bm25_r = r.get("bm25_rank", "N/A")
            faiss_r = r.get("faiss_rank", "N/A")
            print(f"    Rank {r['rank']:2d} | RRF: {r['rrf_score']:.4f} | BM25_rank: {bm25_r} | FAISS_rank: {faiss_r} | DocID: {r['doc_id']}")
            print(f"         Snippet: {snippet}")

        # Case law index search
        print(f"\n--- CASE LAW INDEX ---")
        bm25_c = bm25_case.search(query, top_k=top_k)
        faiss_c = faiss_case.search(query, top_k=top_k)
        rrf_c = reciprocal_rank_fusion(bm25_c, faiss_c, k=rrf_k, top_k=top_k)

        print(f"\n  BM25 Results (top {top_k}):")
        for r in bm25_c:
            snippet = r["text"][:200].replace("\n", " ") + "..."
            print(f"    Rank {r['rank']:2d} | Score: {r['score']:.4f} | DocID: {r['doc_id']}")
            print(f"         Snippet: {snippet}")

        print(f"\n  FAISS Results (top {top_k}):")
        for r in faiss_c:
            snippet = r["text"][:200].replace("\n", " ") + "..."
            print(f"    Rank {r['rank']:2d} | Score: {r['score']:.4f} | DocID: {r['doc_id']}")
            print(f"         Snippet: {snippet}")

        print(f"\n  RRF Hybrid Results (top {top_k}, k={rrf_k}):")
        for r in rrf_c:
            snippet = r["text"][:200].replace("\n", " ") + "..."
            bm25_r = r.get("bm25_rank", "N/A")
            faiss_r = r.get("faiss_rank", "N/A")
            print(f"    Rank {r['rank']:2d} | RRF: {r['rrf_score']:.4f} | BM25_rank: {bm25_r} | FAISS_rank: {faiss_r} | DocID: {r['doc_id']}")
            print(f"         Snippet: {snippet}")


def main():
    """Build separate indexes for statutes and case law, and run smoke test."""
    # Configure logging
    configure_logging(log_level="INFO", log_format="console")

    # Get settings
    settings = get_settings()

    logger.info("starting_index_build", index_dir=str(settings.paths.index_dir))

    # Paths
    processed_dir = Path(settings.paths.processed_data_dir)
    index_dir = Path(settings.paths.index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    # ========== STATUTE INDEX ==========
    statute_texts, statute_ids, statute_meta = load_statute_documents(processed_dir)

    if not statute_texts:
        logger.error("no_statute_documents_found")
        return 1

    bm25_statute, faiss_statute, bm25_stat_path, faiss_stat_path = build_and_save_index(
        "statute_candidates", statute_texts, statute_ids, statute_meta, index_dir, settings
    )

    verify_index_load("statute_candidates", bm25_stat_path, faiss_stat_path, statute_ids)

    # ========== CASE LAW INDEX ==========
    case_texts, case_ids, case_meta = load_case_law_documents(processed_dir)

    if not case_texts:
        logger.error("no_case_law_documents_found")
        return 1

    bm25_case, faiss_case, bm25_case_path, faiss_case_path = build_and_save_index(
        "dev_queries", case_texts, case_ids, case_meta, index_dir, settings
    )

    verify_index_load("dev_queries", bm25_case_path, faiss_case_path, case_ids)

    # Run smoke test with sample queries
    test_queries = [
        "Section 171 Motor Vehicles Act compensation interest",
        "murder case Supreme Court judgment life imprisonment",
        "Section 302 IPC punishment death penalty",
        "Motor Vehicles Act claim tribunal compensation",
        "Supreme Court precedent Article 21 right to life",
    ]

    run_smoke_test_separate(
        bm25_statute, faiss_statute,
        bm25_case, faiss_case,
        test_queries,
        top_k=settings.retrieval.default_top_k,
        rrf_k=settings.retrieval.rrf_k,
    )

    print("\n" + "=" * 80)
    print("INDEX BUILD COMPLETE (Separate Indexes)")
    print("=" * 80)
    print(f"Statute documents: {len(statute_texts)}")
    print(f"Case law documents: {len(case_texts)}")
    print(f"Statute BM25: {bm25_stat_path}")
    print(f"Statute FAISS: {faiss_stat_path}.faiss")
    print(f"Case BM25: {bm25_case_path}")
    print(f"Case FAISS: {faiss_case_path}.faiss")
    print("=" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())
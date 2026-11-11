"""
Data ingestion pipeline for Indian Legal Agentic RAG.

Handles the full data processing pipeline:
validation -> normalization -> chunking -> manifest creation.
"""

import sys
from pathlib import Path
from typing import Any
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .loaders import (
    DatasetLoader,
    load_indiclegalqa_original,
    load_indiclegalqa_revised,
    load_statute_candidates,
    load_precedent_candidates,
    load_queries,
)
from .validators import validate_dataset, DatasetAuditReport
from .normalizers import normalize_dataset
from .manifests import (
    ManifestManager,
    ProcessingStage,
    DatasetManifest,
    ProcessingManifest,
    create_manifest_manager,
)
from ..logging_config import configure_logging, get_logger

logger = get_logger(__name__)


@dataclass
class IngestionConfig:
    """Configuration for ingestion pipeline."""
    chunk_size: int = 512
    chunk_overlap: int = 50
    min_chunk_size: int = 100
    max_chunk_size: int = 1024


class TextChunker:
    """Split text into overlapping chunks for retrieval."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        min_chunk_size: int = 100,
        max_chunk_size: int = 1024,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

    def chunk_text(self, text: str, metadata: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Split text into overlapping chunks with metadata."""
        # Handle array-like values by converting to string FIRST, before any truth value checks
        if isinstance(text, (list, tuple, np.ndarray)):
            text = " ".join(str(x) for x in text)

        # Now safe to check truth value
        text_str = str(text) if text is not None else ""
        if not text_str or not text_str.strip():
            return []

        # Simple word-based chunking
        words = text_str.split()
        if len(words) <= self.chunk_size:
            chunk = {
                "text": text_str,
                "chunk_index": 0,
                "chunk_count": 1,
                "word_count": len(words),
            }
            if metadata:
                chunk.update(metadata)
            return [chunk]

        chunks = []
        start = 0
        chunk_index = 0

        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            # Ensure minimum chunk size
            if len(chunk_words) >= self.min_chunk_size or end == len(words):
                chunk = {
                    "text": chunk_text,
                    "chunk_index": chunk_index,
                    "word_count": len(chunk_words),
                }
                if metadata:
                    chunk.update(metadata)
                chunks.append(chunk)
                chunk_index += 1

            start += self.chunk_size - self.chunk_overlap

        # Update chunk_count in all chunks
        for chunk in chunks:
            chunk["chunk_count"] = len(chunks)

        return chunks

    def chunk_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str,
        metadata_columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """Chunk a text column in a DataFrame, preserving metadata."""
        if text_column not in df.columns:
            raise ValueError(f"Text column '{text_column}' not found in DataFrame")

        all_chunks = []
        metadata_columns = metadata_columns or []

        for idx, row in df.iterrows():
            text = row[text_column]

            # Handle array-like values before checking for NaN/empty
            if isinstance(text, (list, tuple, np.ndarray)):
                text = " ".join(str(x) for x in text)

            # Now safe to check for NaN/empty
            if pd.isna(text) or not str(text).strip():
                continue

            metadata = {col: row[col] for col in metadata_columns if col in df.columns}
            metadata["source_row_id"] = idx

            chunks = self.chunk_text(str(text), metadata)
            all_chunks.extend(chunks)

        if not all_chunks:
            return pd.DataFrame()

        chunked_df = pd.DataFrame(all_chunks)
        logger.info("chunked_dataframe", source_rows=len(df), chunks=len(chunked_df))
        return chunked_df


class IngestionPipeline:
    """Full data ingestion pipeline: validate -> normalize -> chunk -> manifest."""

    def __init__(
        self,
        raw_data_dir: Path,
        processed_data_dir: Path,
        manifest_dir: Path,
        config: IngestionConfig | None = None,
    ):
        self.raw_data_dir = Path(raw_data_dir)
        self.processed_data_dir = Path(processed_data_dir)
        self.manifest_dir = Path(manifest_dir)
        self.config = config or IngestionConfig()

        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_dir.mkdir(parents=True, exist_ok=True)

        self.manifest_manager = create_manifest_manager(self.manifest_dir)
        self.chunker = TextChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            min_chunk_size=self.config.min_chunk_size,
            max_chunk_size=self.config.max_chunk_size,
        )

        # Dataset loading functions
        self.loaders = {
            "indiclegalqa_original": load_indiclegalqa_original,
            "indiclegalqa_revised": load_indiclegalqa_revised,
            "statute_candidates": load_statute_candidates,
            "precedent_candidates": load_precedent_candidates,
            "queries": load_queries,
            "dev_queries": load_queries,  # Use same loader for dev queries
        }

        # Text columns for chunking per dataset type
        self.text_columns = {
            "indiclegalqa_original": "answer",
            "indiclegalqa_revised": "answer",
            "statute_candidates": "text",
            "precedent_candidates": "judgment_text",
            "queries": "query_text",
            "dev_queries": "text",
        }

        # Metadata columns to preserve during chunking
        self.metadata_columns = {
            "indiclegalqa_original": ["case_name", "question", "judgment_date"],
            "indiclegalqa_revised": ["case_name", "question", "judgement_date"],
            "statute_candidates": ["id", "provision_name"],
            "precedent_candidates": ["precedent_id", "case_name", "court", "date"],
            "queries": ["id", "relevant_statutes", "relevant_precedents"],
            "dev_queries": ["id", "case_title", "date", "jurisdiction"],
        }

    def load_raw_dataset(self, dataset_name: str) -> pd.DataFrame:
        """Load raw dataset by name."""
        loader = self.loaders.get(dataset_name)
        if not loader:
            raise ValueError(f"No loader for dataset: {dataset_name}")

        # Find the file path
        dataset_files = {
            "indiclegalqa_original": self.raw_data_dir / "IndicLegalQA Dataset_10K.json",
            "indiclegalqa_revised": self.raw_data_dir / "IndicLegalQA Dataset_10K_Revised.json",
            "statute_candidates": self.raw_data_dir / "statute_candidates.parquet",
            "precedent_candidates": self.raw_data_dir / "precedent_candidates.parquet",
            "queries": self.raw_data_dir / "queries.parquet",
            "dev_queries": self.raw_data_dir / "dev_queries.parquet",
        }

        file_path = dataset_files.get(dataset_name)
        if not file_path or not file_path.exists():
            raise FileNotFoundError(f"Raw data file not found for {dataset_name}: {file_path}")

        return loader(file_path)

    def run_validation(self, df: pd.DataFrame, dataset_name: str) -> DatasetAuditReport:
        """Run validation on dataset."""
        logger.info("running_validation", dataset=dataset_name)
        return validate_dataset(df, dataset_name, dataset_name)

    def run_normalization(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Run normalization on dataset."""
        logger.info("running_normalization", dataset=dataset_name)
        return normalize_dataset(df, dataset_name)

    def run_chunking(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Run chunking on dataset."""
        logger.info("running_chunking", dataset=dataset_name)

        text_col = self.text_columns.get(dataset_name)
        if not text_col or text_col not in df.columns:
            logger.warning("no_text_column_for_chunking", dataset=dataset_name, text_col=text_col)
            return df

        metadata_cols = self.metadata_columns.get(dataset_name, [])
        chunked_df = self.chunker.chunk_dataframe(df, text_col, metadata_cols)

        if len(chunked_df) == 0:
            logger.warning("no_chunks_created", dataset=dataset_name)
            return df

        return chunked_df

    def save_processed_data(self, df: pd.DataFrame, dataset_name: str, stage: ProcessingStage) -> Path:
        """Save processed data to parquet."""
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        file_path = self.processed_data_dir / f"{dataset_name}_{stage.value}.parquet"
        df.to_parquet(file_path, index=False)
        logger.info("saved_processed_data", dataset=dataset_name, stage=stage.value, path=str(file_path))
        return file_path

    def process_dataset(self, dataset_name: str) -> dict[str, Any]:
        """Process a single dataset through the full pipeline."""
        logger.info("processing_dataset", dataset=dataset_name)

        result = {
            "dataset_name": dataset_name,
            "stages_completed": [],
            "manifests": [],
            "errors": [],
        }

        try:
            # Stage 1: Load raw data
            raw_df = self.load_raw_dataset(dataset_name)

            # Stage 2: Validate
            validation_report = self.run_validation(raw_df, dataset_name)
            raw_path = self.raw_data_dir / self.get_raw_filename(dataset_name)

            # Convert validation results to JSON-serializable format
            def serialize_val(obj):
                """Recursively convert numpy/pandas types to native Python types."""
                if hasattr(obj, 'item'):  # numpy scalar
                    return obj.item()
                elif isinstance(obj, dict):
                    return {k: serialize_val(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [serialize_val(v) for v in obj]
                elif isinstance(obj, (bool, int, float, str)) or obj is None:
                    return obj
                else:
                    return str(obj)

            validation_results_serialized = [
                serialize_val(r.__dict__) for r in validation_report.validation_results
            ]

            raw_manifest = self.manifest_manager.create_dataset_manifest(
                name=dataset_name,
                source_path=raw_path,
                df=raw_df,
                stage=ProcessingStage.RAW,
                validation_results=validation_results_serialized,
            )
            self.manifest_manager.save_dataset_manifest(raw_manifest)
            result["manifests"].append(raw_manifest)
            result["stages_completed"].append("raw")

            # Stage 3: Normalize
            normalized_df = self.run_normalization(raw_df, dataset_name)
            normalized_path = self.save_processed_data(normalized_df, dataset_name, ProcessingStage.NORMALIZED)
            normalized_manifest = self.manifest_manager.create_dataset_manifest(
                name=dataset_name,
                source_path=normalized_path,
                df=normalized_df,
                stage=ProcessingStage.NORMALIZED,
                parent_hash=raw_manifest.hash,
            )
            self.manifest_manager.save_dataset_manifest(normalized_manifest)
            result["manifests"].append(normalized_manifest)
            result["stages_completed"].append("normalized")

            # Stage 4: Chunk
            chunked_df = self.run_chunking(normalized_df, dataset_name)
            chunked_path = self.save_processed_data(chunked_df, dataset_name, ProcessingStage.CHUNKED)
            chunked_manifest = self.manifest_manager.create_dataset_manifest(
                name=dataset_name,
                source_path=chunked_path,
                df=chunked_df,
                stage=ProcessingStage.CHUNKED,
                parent_hash=normalized_manifest.hash,
            )
            self.manifest_manager.save_dataset_manifest(chunked_manifest)
            result["manifests"].append(chunked_manifest)
            result["stages_completed"].append("chunked")

            logger.info("dataset_processing_complete", dataset=dataset_name, stages=result["stages_completed"])

        except Exception as e:
            logger.error("dataset_processing_failed", dataset=dataset_name, error=str(e), exc_info=True)
            result["errors"].append(str(e))

        return result

    def get_raw_filename(self, dataset_name: str) -> str:
        """Get raw filename for dataset."""
        filenames = {
            "indiclegalqa_original": "IndicLegalQA Dataset_10K.json",
            "indiclegalqa_revised": "IndicLegalQA Dataset_10K_Revised.json",
            "statute_candidates": "statute_candidates.parquet",
            "precedent_candidates": "precedent_candidates.parquet",
            "queries": "queries.parquet",
            "dev_queries": "dev_queries.parquet",
        }
        return filenames.get(dataset_name, f"{dataset_name}.parquet")

    def process_all(self, dataset_names: list[str] | None = None) -> ProcessingManifest:
        """Process all datasets through the pipeline."""
        if dataset_names is None:
            dataset_names = list(self.loaders.keys())

        run_manifest = self.manifest_manager.create_processing_run(config_hash="ingestion_v1")

        for dataset_name in dataset_names:
            logger.info("starting_dataset_ingestion", dataset=dataset_name)
            result = self.process_dataset(dataset_name)
            run_manifest.datasets.extend(result["manifests"])
            run_manifest.errors.extend(result["errors"])

        run_manifest.completed_at = datetime.now(timezone.utc).isoformat()
        run_manifest.status = "completed" if not run_manifest.errors else "completed_with_errors"
        self.manifest_manager.save_processing_run(run_manifest)

        logger.info("ingestion_complete", run_id=run_manifest.run_id, datasets=len(dataset_names))
        return run_manifest


def create_ingestion_pipeline(
    raw_data_dir: Path | str = "data/raw",
    processed_data_dir: Path | str = "data/processed",
    manifest_dir: Path | str = "data/manifests",
    config: IngestionConfig | None = None,
) -> IngestionPipeline:
    """Factory function to create IngestionPipeline."""
    return IngestionPipeline(
        raw_data_dir=Path(raw_data_dir),
        processed_data_dir=Path(processed_data_dir),
        manifest_dir=Path(manifest_dir),
        config=config,
    )
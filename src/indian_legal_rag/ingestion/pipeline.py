"""
Ingestion pipeline for Indian Legal Agentic RAG.

Orchestrates loading, validation, normalization, chunking, and manifest creation.
"""

from pathlib import Path
from typing import Any
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd
import yaml

from ..config import get_settings
from ..logging_config import get_logger
from ..data.loaders import (
    DatasetLoader,
    load_indiclegalqa_original,
    load_indiclegalqa_revised,
    load_statute_candidates,
    load_precedent_candidates,
    load_queries,
)
from ..data.validators import validate_dataset, DatasetAuditReport
from ..data.normalizers import normalize_dataset
from ..data.manifests import ManifestManager, ProcessingStage, DatasetManifest
from .chunking import chunk_dataset, get_chunker

logger = get_logger(__name__)


@dataclass
class IngestionResult:
    """Result of ingestion pipeline."""
    dataset_name: str
    stage: ProcessingStage
    input_records: int
    output_records: int
    manifest: DatasetManifest
    audit_report: DatasetAuditReport | None = None
    errors: list[str] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


class IngestionPipeline:
    """Main ingestion pipeline."""

    def __init__(self, config_path: Path | None = None):
        self.settings = get_settings()
        self.manifest_manager = ManifestManager(self.settings.paths.manifest_dir)
        self.loader = DatasetLoader()
        self.config = self._load_config(config_path) if config_path else {}

    def _load_config(self, config_path: Path) -> dict[str, Any]:
        """Load pipeline configuration."""
        with open(config_path, "r") as f:
            return yaml.safe_load(f) or {}

    def run_full_ingestion(self) -> list[IngestionResult]:
        """Run ingestion for all configured datasets."""
        results = []

        for dataset_config in self.settings.data.datasets:
            try:
                result = self.ingest_dataset(dataset_config)
                results.append(result)
            except Exception as e:
                logger.error("ingestion_failed", dataset=dataset_config.name, error=str(e))
                results.append(IngestionResult(
                    dataset_name=dataset_config.name,
                    stage=ProcessingStage.RAW,
                    input_records=0,
                    output_records=0,
                    manifest=None,
                    errors=[str(e)]
                ))

        return results

    def ingest_dataset(self, dataset_config: Any) -> IngestionResult:
        """Ingest a single dataset through all stages."""
        name = dataset_config.name
        source_path = Path(dataset_config.path)
        format = dataset_config.format

        logger.info("starting_ingestion", dataset=name, path=str(source_path))

        # Stage 1: Load raw data
        raw_df = self.loader.load_dataframe(source_path, format)
        logger.info("loaded_raw_data", dataset=name, records=len(raw_df))

        # Create raw manifest
        raw_manifest = self.manifest_manager.create_dataset_manifest(
            name=name,
            source_path=source_path,
            df=raw_df,
            stage=ProcessingStage.RAW,
        )
        self.manifest_manager.save_dataset_manifest(raw_manifest)

        # Stage 2: Validate
        audit_report = validate_dataset(raw_df, name, name)
        logger.info("validation_complete", dataset=name, passed=all(r.passed for r in audit_report.validation_results))

        # Create validated manifest
        validated_manifest = self.manifest_manager.create_dataset_manifest(
            name=name,
            source_path=source_path,
            df=raw_df,
            stage=ProcessingStage.VALIDATED,
            parent_hash=raw_manifest.hash,
            validation_results=[r.__dict__ for r in audit_report.validation_results],
        )
        self.manifest_manager.save_dataset_manifest(validated_manifest)

        # Stage 3: Normalize
        normalized_df = normalize_dataset(raw_df, name)
        logger.info("normalization_complete", dataset=name, records=len(normalized_df))

        # Create normalized manifest
        normalized_manifest = self.manifest_manager.create_dataset_manifest(
            name=name,
            source_path=source_path,
            df=normalized_df,
            stage=ProcessingStage.NORMALIZED,
            parent_hash=validated_manifest.hash,
        )
        self.manifest_manager.save_dataset_manifest(normalized_manifest)

        # Stage 4: Chunk
        chunked_df = self._chunk_dataset(normalized_df, name)
        logger.info("chunking_complete", dataset=name, chunks=len(chunked_df))

        # Create chunked manifest
        chunked_manifest = self.manifest_manager.create_dataset_manifest(
            name=name,
            source_path=source_path,
            df=chunked_df,
            stage=ProcessingStage.CHUNKED,
            parent_hash=normalized_manifest.hash,
        )
        self.manifest_manager.save_dataset_manifest(chunked_manifest)

        # Save processed data
        output_path = self.settings.paths.processed_data_dir / f"{name}.parquet"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        chunked_df.to_parquet(output_path, index=False)
        logger.info("saved_processed_data", dataset=name, path=str(output_path))

        return IngestionResult(
            dataset_name=name,
            stage=ProcessingStage.CHUNKED,
            input_records=len(raw_df),
            output_records=len(chunked_df),
            manifest=chunked_manifest,
            audit_report=audit_report,
        )

    def _chunk_dataset(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Chunk dataset based on its type."""
        chunking_config = self.config.get("chunking", {})

        if "indiclegalqa" in dataset_name:
            # For QA datasets, combine question and answer
            if "question" in df.columns and "answer" in df.columns:
                df = df.copy()
                df["combined_text"] = df["question"] + " " + df["answer"]
                text_col = "combined_text"
            else:
                text_col = "answer" if "answer" in df.columns else "question"
            id_col = "question_id" if "question_id" in df.columns else df.columns[0]
            return chunk_dataset(df, "qa", text_col, id_col,
                                max_chunk_size=chunking_config.get("qa_max_size", 1024))

        elif "statute" in dataset_name:
            text_col = "section_text" if "section_text" in df.columns else df.columns[0]
            id_col = "statute_id" if "statute_id" in df.columns else df.columns[0]
            return chunk_dataset(df, "statute", text_col, id_col,
                                max_chunk_size=chunking_config.get("statute_max_size", 1024),
                                min_chunk_size=chunking_config.get("statute_min_size", 100),
                                overlap=chunking_config.get("statute_overlap", 50))

        elif "precedent" in dataset_name:
            text_col = "judgment_text" if "judgment_text" in df.columns else df.columns[0]
            id_col = "precedent_id" if "precedent_id" in df.columns else df.columns[0]
            return chunk_dataset(df, "precedent", text_col, id_col,
                                max_chunk_size=chunking_config.get("precedent_max_size", 1024),
                                min_chunk_size=chunking_config.get("precedent_min_size", 100),
                                overlap=chunking_config.get("precedent_overlap", 50))

        elif "queries" in dataset_name:
            text_col = "query_text" if "query_text" in df.columns else df.columns[0]
            id_col = "query_id" if "query_id" in df.columns else df.columns[0]
            return chunk_dataset(df, "qa", text_col, id_col,
                                max_chunk_size=chunking_config.get("query_max_size", 512))

        else:
            # Default chunking
            text_col = df.columns[0]
            id_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
            return chunk_dataset(df, "default", text_col, id_col)


def run_ingestion(config_path: Path | None = None) -> list[IngestionResult]:
    """Run the ingestion pipeline."""
    pipeline = IngestionPipeline(config_path)
    return pipeline.run_full_ingestion()
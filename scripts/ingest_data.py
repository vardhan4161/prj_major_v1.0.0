#!/usr/bin/env python
"""
Data ingestion script for Indian Legal Agentic RAG.

Processes all datasets through the full pipeline:
validation -> normalization -> chunking -> manifest creation.
Saves processed data to data/processed/ and manifests to data/manifests/.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from indian_legal_rag.config import get_settings
from indian_legal_rag.logging_config import configure_logging, get_logger
from indian_legal_rag.data.ingestion import IngestionPipeline, IngestionConfig, create_ingestion_pipeline

logger = get_logger(__name__)


def main():
    """Run data ingestion pipeline."""
    # Configure logging
    configure_logging(log_level="INFO", log_format="console")

    # Get settings
    settings = get_settings()

    logger.info("starting_data_ingestion", project_root=str(settings.paths.raw_data_dir.parent.parent))

    # Create ingestion config from settings
    config = IngestionConfig(
        chunk_size=settings.data.chunk_size,
        chunk_overlap=settings.data.chunk_overlap,
        min_chunk_size=settings.data.min_chunk_size,
        max_chunk_size=settings.data.max_chunk_size,
    )

    # Create and run ingestion pipeline
    pipeline = create_ingestion_pipeline(
        raw_data_dir=settings.paths.raw_data_dir,
        processed_data_dir=settings.paths.processed_data_dir,
        manifest_dir=settings.paths.manifest_dir,
        config=config,
    )

    # Get dataset names from settings
    dataset_names = [ds.name for ds in settings.data.datasets]

    logger.info("ingestion_datasets", datasets=dataset_names)

    # Process all datasets
    run_manifest = pipeline.process_all(dataset_names)

    # Print summary
    print("\n" + "=" * 60)
    print("DATA INGESTION SUMMARY")
    print("=" * 60)

    print(f"\nRun ID: {run_manifest.run_id}")
    print(f"Status: {run_manifest.status}")
    print(f"Started: {run_manifest.started_at}")
    print(f"Completed: {run_manifest.completed_at}")
    print(f"Datasets processed: {len(run_manifest.datasets)}")

    # Group by dataset
    from collections import defaultdict
    datasets = defaultdict(list)
    for manifest in run_manifest.datasets:
        datasets[manifest.name].append(manifest)

    for name, manifests in datasets.items():
        print(f"\n{name}:")
        for m in manifests:
            print(f"  {m.stage.value}: {m.record_count} records, hash={m.hash}")

    if run_manifest.errors:
        print(f"\nErrors: {len(run_manifest.errors)}")
        for error in run_manifest.errors:
            print(f"  - {error}")

    print("\n" + "=" * 60)
    print(f"Processed data saved to: {settings.paths.processed_data_dir}")
    print(f"Manifests saved to: {settings.paths.manifest_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
"""
Data manifests for Indian Legal Agentic RAG.

Tracks dataset lineage, versions, hashes, and processing history
for reproducibility.
"""

import json
import hashlib
from pathlib import Path
from typing import Any
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum

import pandas as pd
import orjson

from ..logging_config import get_logger

logger = get_logger(__name__)


class ProcessingStage(Enum):
    """Data processing stages."""
    RAW = "raw"
    VALIDATED = "validated"
    NORMALIZED = "normalized"
    CHUNKED = "chunked"
    INDEXED = "indexed"


@dataclass
class DatasetManifest:
    """Manifest for a single dataset."""
    name: str
    source_path: str
    stage: ProcessingStage
    record_count: int
    columns: list[str]
    dtypes: dict[str, str]
    hash: str
    size_bytes: int
    created_at: str
    processed_at: str | None = None
    parent_hash: str | None = None
    processing_steps: list[dict[str, Any]] = field(default_factory=list)
    validation_results: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        data["stage"] = self.stage.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetManifest":
        """Create from dictionary."""
        data = data.copy()
        data["stage"] = ProcessingStage(data["stage"])
        return cls(**data)


@dataclass
class ProcessingManifest:
    """Manifest for a processing run."""
    run_id: str
    started_at: str
    completed_at: str | None = None
    status: str = "running"  # running, completed, failed
    datasets: list[DatasetManifest] = field(default_factory=list)
    config_hash: str = ""
    errors: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProcessingManifest":
        return cls(**data)


class ManifestManager:
    """Manage dataset and processing manifests."""

    def __init__(self, manifest_dir: Path):
        self.manifest_dir = Path(manifest_dir)
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        self.datasets_file = self.manifest_dir / "datasets.jsonl"
        self.runs_file = self.manifest_dir / "runs.jsonl"

    def _compute_hash(self, df: pd.DataFrame) -> str:
        """Compute hash of DataFrame for lineage tracking."""
        # Use a deterministic sample for large datasets
        if len(df) > 10000:
            sample = df.sample(n=10000, random_state=42)
        else:
            sample = df
        content = sample.to_json(orient="records")
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def _compute_file_hash(self, path: Path) -> str:
        """Compute hash of file."""
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()[:16]

    def create_dataset_manifest(
        self,
        name: str,
        source_path: Path,
        df: pd.DataFrame,
        stage: ProcessingStage,
        parent_hash: str | None = None,
        validation_results: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DatasetManifest:
        """Create a dataset manifest."""
        now = datetime.now(timezone.utc).isoformat()

        manifest = DatasetManifest(
            name=name,
            source_path=str(source_path),
            stage=stage,
            record_count=len(df),
            columns=list(df.columns),
            dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
            hash=self._compute_hash(df),
            size_bytes=source_path.stat().st_size if source_path.exists() else 0,
            created_at=now,
            processed_at=now if stage != ProcessingStage.RAW else None,
            parent_hash=parent_hash,
            validation_results=validation_results or [],
            metadata=metadata or {},
        )

        return manifest

    def save_dataset_manifest(self, manifest: DatasetManifest) -> None:
        """Save dataset manifest to JSONL file."""
        with open(self.datasets_file, "a", encoding="utf-8") as f:
            f.write(orjson.dumps(manifest.to_dict()).decode() + "\n")
        logger.info("saved_dataset_manifest", name=manifest.name, stage=manifest.stage.value, hash=manifest.hash)

    def load_dataset_manifests(self) -> list[DatasetManifest]:
        """Load all dataset manifests."""
        if not self.datasets_file.exists():
            return []

        manifests = []
        with open(self.datasets_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    manifests.append(DatasetManifest.from_dict(orjson.loads(line)))
        return manifests

    def get_latest_manifest(self, name: str, stage: ProcessingStage | None = None) -> DatasetManifest | None:
        """Get the latest manifest for a dataset."""
        manifests = self.load_dataset_manifests()
        filtered = [m for m in manifests if m.name == name]
        if stage:
            filtered = [m for m in filtered if m.stage == stage]
        if not filtered:
            return None
        return max(filtered, key=lambda m: m.created_at)

    def create_processing_run(self, config_hash: str) -> ProcessingManifest:
        """Create a new processing run manifest."""
        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        manifest = ProcessingManifest(
            run_id=run_id,
            started_at=datetime.now(timezone.utc).isoformat(),
            config_hash=config_hash,
        )
        return manifest

    def save_processing_run(self, manifest: ProcessingManifest) -> None:
        """Save processing run manifest."""
        with open(self.runs_file, "a", encoding="utf-8") as f:
            f.write(orjson.dumps(manifest.to_dict()).decode() + "\n")
        logger.info("saved_processing_run", run_id=manifest.run_id, status=manifest.status)

    def update_processing_run(self, manifest: ProcessingManifest) -> None:
        """Update an existing processing run (rewrite the file)."""
        runs = self.load_processing_runs()
        runs = [r for r in runs if r.run_id != manifest.run_id]
        runs.append(manifest)

        with open(self.runs_file, "w", encoding="utf-8") as f:
            for run in runs:
                f.write(orjson.dumps(run.to_dict()).decode() + "\n")

    def load_processing_runs(self) -> list[ProcessingManifest]:
        """Load all processing runs."""
        if not self.runs_file.exists():
            return []

        runs = []
        with open(self.runs_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    runs.append(ProcessingManifest.from_dict(orjson.loads(line)))
        return runs

    def get_lineage(self, dataset_name: str) -> list[DatasetManifest]:
        """Get full lineage for a dataset."""
        manifests = self.load_dataset_manifests()
        return [m for m in manifests if m.name == dataset_name]

    def verify_lineage(self, dataset_name: str) -> dict[str, Any]:
        """Verify dataset lineage integrity."""
        lineage = self.get_lineage(dataset_name)
        if not lineage:
            return {"valid": False, "error": "No lineage found"}

        # Sort by creation time
        lineage.sort(key=lambda m: m.created_at)

        issues = []
        for i, manifest in enumerate(lineage):
            if i > 0:
                prev = lineage[i - 1]
                if manifest.parent_hash and manifest.parent_hash != prev.hash:
                    issues.append(f"Hash mismatch: {manifest.name} parent_hash={manifest.parent_hash} != previous hash={prev.hash}")

        return {
            "valid": len(issues) == 0,
            "dataset": dataset_name,
            "stages": [m.stage.value for m in lineage],
            "hashes": [m.hash for m in lineage],
            "issues": issues,
        }


def create_manifest_manager(manifest_dir: Path | str = "data/manifests") -> ManifestManager:
    """Factory function to create ManifestManager."""
    return ManifestManager(Path(manifest_dir))
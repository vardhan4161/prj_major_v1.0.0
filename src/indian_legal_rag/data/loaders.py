"""
Data loaders for Indian Legal Agentic RAG.

Supports loading various dataset formats (JSON, Parquet) with validation.
"""

import json
from pathlib import Path
from typing import Any, Iterator
from abc import ABC, abstractmethod

import pandas as pd
import orjson

from ..logging_config import get_logger

logger = get_logger(__name__)


class DataLoader(ABC):
    """Abstract base class for data loaders."""

    @abstractmethod
    def load(self, path: Path) -> Iterator[dict[str, Any]]:
        """Load records from a file."""
        pass

    @abstractmethod
    def load_dataframe(self, path: Path) -> pd.DataFrame:
        """Load records as a pandas DataFrame."""
        pass


class JSONLoader(DataLoader):
    """Loader for JSON and JSONL files."""

    def load(self, path: Path) -> Iterator[dict[str, Any]]:
        """Load records from a JSON/JSONL file."""
        logger.info("loading_json", path=str(path))

        if path.suffix == ".jsonl":
            with open(path, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield orjson.loads(line)
                    except orjson.JSONDecodeError as e:
                        logger.warning("json_decode_error", path=str(path), line=line_num, error=str(e))
        else:
            with open(path, "r", encoding="utf-8") as f:
                data = orjson.loads(f.read())
                if isinstance(data, list):
                    for item in data:
                        yield item
                elif isinstance(data, dict):
                    yield data
                else:
                    logger.warning("unexpected_json_structure", path=str(path), type=type(data).__name__)

    def load_dataframe(self, path: Path) -> pd.DataFrame:
        """Load JSON/JSONL file as DataFrame."""
        records = list(self.load(path))
        return pd.DataFrame(records)


class ParquetLoader(DataLoader):
    """Loader for Parquet files."""

    def load(self, path: Path) -> Iterator[dict[str, Any]]:
        """Load records from a Parquet file."""
        logger.info("loading_parquet", path=str(path))
        df = pd.read_parquet(path)
        for _, row in df.iterrows():
            yield row.to_dict()

    def load_dataframe(self, path: Path) -> pd.DataFrame:
        """Load Parquet file as DataFrame."""
        logger.info("loading_parquet_dataframe", path=str(path))
        return pd.read_parquet(path)


class DatasetLoader:
    """Unified loader for different dataset formats."""

    def __init__(self):
        self._loaders: dict[str, DataLoader] = {
            "json": JSONLoader(),
            "jsonl": JSONLoader(),
            "parquet": ParquetLoader(),
        }

    def get_loader(self, format: str) -> DataLoader:
        """Get loader for a format."""
        loader = self._loaders.get(format.lower())
        if not loader:
            raise ValueError(f"Unsupported format: {format}")
        return loader

    def load(self, path: Path, format: str | None = None) -> Iterator[dict[str, Any]]:
        """Load records from a file, auto-detecting format if not specified."""
        if format is None:
            format = path.suffix.lstrip(".")
        loader = self.get_loader(format)
        return loader.load(path)

    def load_dataframe(self, path: Path, format: str | None = None) -> pd.DataFrame:
        """Load file as DataFrame, auto-detecting format if not specified."""
        if format is None:
            format = path.suffix.lstrip(".")
        loader = self.get_loader(format)
        return loader.load_dataframe(path)

    def load_multiple(self, paths: list[Path], format: str | None = None) -> pd.DataFrame:
        """Load multiple files and concatenate."""
        dataframes = []
        for path in paths:
            df = self.load_dataframe(path, format)
            dataframes.append(df)
        if dataframes:
            return pd.concat(dataframes, ignore_index=True)
        return pd.DataFrame()


def load_indiclegalqa_original(path: Path) -> pd.DataFrame:
    """Load original IndicLegalQA dataset with expected schema."""
    loader = DatasetLoader()
    df = loader.load_dataframe(path)
    logger.info("loaded_indiclegalqa_original", path=str(path), records=len(df))
    return df


def load_indiclegalqa_revised(path: Path) -> pd.DataFrame:
    """Load revised IndicLegalQA dataset with expected schema."""
    loader = DatasetLoader()
    df = loader.load_dataframe(path)
    logger.info("loaded_indiclegalqa_revised", path=str(path), records=len(df))
    return df


def load_statute_candidates(path: Path) -> pd.DataFrame:
    """Load statute candidates Parquet file."""
    loader = DatasetLoader()
    df = loader.load_dataframe(path)
    logger.info("loaded_statute_candidates", path=str(path), records=len(df))
    return df


def load_precedent_candidates(path: Path) -> pd.DataFrame:
    """Load precedent candidates Parquet file."""
    loader = DatasetLoader()
    df = loader.load_dataframe(path)
    logger.info("loaded_precedent_candidates", path=str(path), records=len(df))
    return df


def load_queries(path: Path) -> pd.DataFrame:
    """Load queries Parquet file with relevance labels."""
    loader = DatasetLoader()
    df = loader.load_dataframe(path)
    logger.info("loaded_queries", path=str(path), records=len(df))
    return df
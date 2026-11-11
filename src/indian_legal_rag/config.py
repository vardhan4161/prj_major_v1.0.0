"""
Configuration management for Indian Legal Agentic RAG.

Loads configuration from YAML files and environment variables.
"""

import os
from pathlib import Path
from typing import Any, Optional
from functools import lru_cache

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseModel):
    """Application configuration."""
    name: str = "indian-legal-agentic-rag"
    version: str = "0.1.0"
    environment: str = "development"
    log_level: str = "INFO"
    log_format: str = "json"


class PathsConfig(BaseModel):
    """Path configuration."""
    raw_data_dir: Path = Path("data/raw")
    interim_data_dir: Path = Path("data/interim")
    processed_data_dir: Path = Path("data/processed")
    index_dir: Path = Path("data/indexes")
    manifest_dir: Path = Path("data/manifests")
    output_dir: Path = Path("outputs")
    log_dir: Path = Path("outputs/logs")


class DatasetConfig(BaseModel):
    """Dataset configuration."""
    name: str
    path: Path
    format: str
    description: str = ""


class DataConfig(BaseModel):
    """Data processing configuration."""
    datasets: list[DatasetConfig] = Field(default_factory=list)
    chunk_size: int = 512
    chunk_overlap: int = 50
    min_chunk_size: int = 100
    max_chunk_size: int = 1024


class EmbeddingConfig(BaseModel):
    """Embedding model configuration."""
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str = "cpu"
    batch_size: int = 32
    normalize_embeddings: bool = True


class LLMConfig(BaseModel):
    """LLM configuration."""
    provider: str = "none"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout: int = 60
    max_retries: int = 3
    # Free-tier only mode - requires explicit provider/model, validates against allowlist
    free_tier_only: bool = True
    # Explicit provider and model (required when free_tier_only=True)
    explicit_provider: str | None = None
    explicit_model: str | None = None
    # Provider-specific configuration
    provider_config: dict[str, Any] = Field(default_factory=dict)


class AgentConfig(BaseModel):
    """Agent configuration."""
    max_tool_calls: int = 10
    max_iterations: int = 5
    evidence_threshold: float = 0.7
    enable_case_tools: bool = True
    enable_statute_tools: bool = True
    enable_full_document_lookup: bool = True


class RetrievalConfig(BaseModel):
    """Retrieval configuration."""
    default_top_k: int = 10
    bm25_weight: float = 0.5
    semantic_weight: float = 0.5
    rrf_k: int = 60


class EvaluationConfig(BaseModel):
    """Evaluation configuration."""
    split: str = "test"
    metrics: list[str] = Field(default_factory=list)
    baselines: list[str] = Field(default_factory=list)


class EvidencePolicyConfig(BaseModel):
    """Evidence policy configuration."""
    verification_backend: str = "jaccard"  # jaccard, crossencoder, nli, hybrid
    min_support_threshold: float = 0.3
    require_source_validation: bool = True
    crossencoder_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    nli_entailment_threshold: float = 0.5
    nli_contradiction_threshold: float = 0.5
    enable_negation_detection: bool = True
    device: str = "cpu"


class Settings(BaseSettings):
    """Main settings class that loads from YAML and environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app: AppConfig = Field(default_factory=AppConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    evidence_policy: EvidencePolicyConfig = Field(default_factory=EvidencePolicyConfig)


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load configuration from a YAML file."""
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge_configs(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two configuration dictionaries."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    return result


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get application settings, loading from YAML config files and environment."""
    config_dir = Path(__file__).parent.parent.parent / "config"

    # Load base configuration from YAML files
    app_config = load_yaml_config(config_dir / "app.yaml")

    # Remove llm config from YAML to allow .env to take precedence
    # (pydantic-settings loads from .env automatically, but explicit kwargs override env)
    app_config.pop("llm", None)

    # Create settings instance (will load from .env)
    settings = Settings(**app_config)

    return settings


def get_config_value(key: str, default: Any = None) -> Any:
    """Get a configuration value by dot-separated key."""
    settings = get_settings()
    keys = key.split(".")
    value = settings
    for k in keys:
        if hasattr(value, k):
            value = getattr(value, k)
        elif isinstance(value, dict) and k in value:
            value = value[k]
        else:
            return default
    return value
from dotenv import load_dotenv
load_dotenv('.env')

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import BaseModel, Field
from typing import Optional, Any
from pathlib import Path

class LLMConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        env_nested_delimiter='__',
        extra='ignore',
    )
    provider: str = 'none'
    model: str = 'gpt-4o-mini'
    free_tier_only: bool = True
    explicit_provider: Optional[str] = None
    explicit_model: Optional[str] = None

class AppConfig(BaseModel):
    name: str = 'indian-legal-agentic-rag'
    version: str = '0.1.0'
    environment: str = 'development'
    log_level: str = 'INFO'
    log_format: str = 'json'

class PathsConfig(BaseModel):
    raw_data_dir: Path = Path("data/raw")
    interim_data_dir: Path = Path("data/interim")
    processed_data_dir: Path = Path("data/processed")
    index_dir: Path = Path("data/indexes")
    manifest_dir: Path = Path("data/manifests")
    output_dir: Path = Path("outputs")
    log_dir: Path = Path("outputs/logs")

class DataConfig(BaseModel):
    chunk_size: int = 512
    chunk_overlap: int = 50
    min_chunk_size: int = 100
    max_chunk_size: int = 1024

class EmbeddingConfig(BaseModel):
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str = "cpu"
    batch_size: int = 32
    normalize_embeddings: bool = True

class AgentConfig(BaseModel):
    max_tool_calls: int = 10
    max_iterations: int = 5
    evidence_threshold: float = 0.7
    enable_case_tools: bool = True
    enable_statute_tools: bool = True
    enable_full_document_lookup: bool = True

class RetrievalConfig(BaseModel):
    default_top_k: int = 10
    bm25_weight: float = 0.5
    semantic_weight: float = 0.5
    rrf_k: int = 60

class EvaluationConfig(BaseModel):
    split: str = "test"
    metrics: list[str] = Field(default_factory=list)
    baselines: list[str] = Field(default_factory=list)

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        env_nested_delimiter='__',
        extra='ignore',
    )
    app: AppConfig = Field(default_factory=AppConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

# Load YAML config
import yaml
config_dir = Path("config")
app_config = yaml.safe_load(open(config_dir / "app.yaml"))
print("YAML keys:", list(app_config.keys()))

# Remove llm
yaml_llm_config = app_config.pop("llm", None)
print("YAML llm config:", yaml_llm_config)

# Create settings
print("\n=== Settings with app_config (no llm) ===")
s = Settings(**app_config)
print('llm.free_tier_only:', s.llm.free_tier_only)
print('llm.provider:', s.llm.provider)
print('llm.explicit_provider:', s.llm.explicit_provider)
print('llm.explicit_model:', s.llm.explicit_model)

# Now apply YAML fallback
print("\n=== After YAML fallback ===")
llm_defaults = LLMConfig()
print('llm_defaults.free_tier_only:', llm_defaults.free_tier_only)
print('s.llm.free_tier_only:', s.llm.free_tier_only)
print('Are they equal?', s.llm.free_tier_only == llm_defaults.free_tier_only)

for key, value in yaml_llm_config.items():
    current_value = getattr(s.llm, key, None)
    default_value = getattr(llm_defaults, key, None)
    print(f'  {key}: current={current_value}, default={default_value}, yaml={value}')
    if current_value == default_value:
        setattr(s.llm, key, value)
        print(f'    -> Applied YAML value: {value}')

print('\nFinal llm.free_tier_only:', s.llm.free_tier_only)
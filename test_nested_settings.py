from dotenv import load_dotenv
load_dotenv('.env')

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import Optional, Any
from functools import lru_cache
from pathlib import Path
import yaml

class LLMConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        env_nested_delimiter='__',
        extra='ignore',
    )
    provider: str = 'none'
    model: str = 'gpt-4o-mini'
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout: int = 60
    max_retries: int = 3
    free_tier_only: bool = True
    explicit_provider: Optional[str] = None
    explicit_model: Optional[str] = None
    provider_config: dict[str, Any] = Field(default_factory=dict)

class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        env_nested_delimiter='__',
        extra='ignore',
    )
    name: str = 'indian-legal-agentic-rag'
    version: str = '0.1.0'
    environment: str = 'development'
    log_level: str = 'INFO'
    log_format: str = 'json'

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        env_nested_delimiter='__',
        extra='ignore',
    )
    app: AppConfig = Field(default_factory=AppConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

# Test 1: Direct Settings creation
print("=== Test 1: Direct Settings() ===")
s1 = Settings()
print('llm.free_tier_only:', s1.llm.free_tier_only)
print('llm.provider:', s1.llm.provider)

# Test 2: Settings with app config from YAML
print("\n=== Test 2: Settings with app config ===")
app_config = {'name': 'test', 'version': '1.0'}
s2 = Settings(app=app_config)
print('llm.free_tier_only:', s2.llm.free_tier_only)
print('llm.provider:', s2.llm.provider)

# Test 3: Settings with llm config from YAML
print("\n=== Test 3: Settings with llm config from YAML ===")
llm_config = {'provider': 'none', 'free_tier_only': False}
s3 = Settings(llm=llm_config)
print('llm.free_tier_only:', s3.llm.free_tier_only)
print('llm.provider:', s3.llm.provider)
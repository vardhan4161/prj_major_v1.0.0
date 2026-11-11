from dotenv import load_dotenv
load_dotenv('.env')

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import Optional

class TestSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        env_nested_delimiter='__',
        extra='ignore',
    )
    llm_provider: str = 'none'
    llm_model: str = 'gpt-4o-mini'
    llm_free_tier_only: bool = False
    llm_explicit_provider: Optional[str] = None
    llm_explicit_model: Optional[str] = None

s = TestSettings()
print('llm_provider:', s.llm_provider)
print('llm_model:', s.llm_model)
print('llm_free_tier_only:', s.llm_free_tier_only)
print('llm_explicit_provider:', s.llm_explicit_provider)
print('llm_explicit_model:', s.llm_explicit_model)
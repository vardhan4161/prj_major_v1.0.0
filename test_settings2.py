from dotenv import load_dotenv
load_dotenv('.env')

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import Optional

class LLMConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        env_nested_delimiter='__',
        extra='ignore',
    )
    provider: str = 'none'
    model: str = 'gpt-4o-mini'
    free_tier_only: bool = False
    explicit_provider: Optional[str] = None
    explicit_model: Optional[str] = None

class TestSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        env_nested_delimiter='__',
        extra='ignore',
    )
    llm: LLMConfig = Field(default_factory=LLMConfig)

s = TestSettings()
print('llm.provider:', s.llm.provider)
print('llm.model:', s.llm.model)
print('llm.free_tier_only:', s.llm.free_tier_only)
print('llm.explicit_provider:', s.llm.explicit_provider)
print('llm.explicit_model:', s.llm.explicit_model)
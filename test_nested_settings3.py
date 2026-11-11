from dotenv import load_dotenv
load_dotenv('.env')

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import Optional, Any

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

class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        env_nested_delimiter='__',
        extra='ignore',
    )
    name: str = 'default'
    version: str = '1.0'

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        env_nested_delimiter='__',
        extra='ignore',
    )
    app: AppConfig = Field(default_factory=AppConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

# Test: Settings with app config from YAML (simulating get_settings)
print("=== Settings with app config ===")
app_config = {'name': 'test', 'version': '2.0'}
s = Settings(app=app_config)
print('llm.free_tier_only:', s.llm.free_tier_only)
print('llm.provider:', s.llm.provider)
print('llm.explicit_provider:', s.llm.explicit_provider)
print('llm.explicit_model:', s.llm.explicit_model)

# Test: Settings without any kwargs
print("\n=== Settings without kwargs ===")
s2 = Settings()
print('llm.free_tier_only:', s2.llm.free_tier_only)
print('llm.provider:', s2.llm.provider)
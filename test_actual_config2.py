from dotenv import load_dotenv
load_dotenv('.env')

import sys
sys.path.insert(0, 'src')

from indian_legal_rag.config import get_settings, LLMConfig

# Check what LLMConfig() returns directly
print("=== Direct LLMConfig() ===")
llm_direct = LLMConfig()
print('free_tier_only:', llm_direct.free_tier_only)
print('provider:', llm_direct.provider)

# Check get_settings
print("\n=== get_settings() ===")
s = get_settings()
print('llm.free_tier_only:', s.llm.free_tier_only)
print('llm.provider:', s.llm.provider)
print('llm.explicit_provider:', s.llm.explicit_provider)
print('llm.explicit_model:', s.llm.explicit_model)

# Check the YAML config
import yaml
from pathlib import Path
config_dir = Path(__file__).parent / "config"
app_config = yaml.safe_load(open(config_dir / "app.yaml"))
print("\n=== YAML llm config ===")
print(app_config.get('llm'))
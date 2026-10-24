import os
import json

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config_data = json.load(f)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", config_data.get("OPENAI_API_KEY", ""))
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", config_data.get("OPENAI_BASE_URL", ""))

if OPENAI_API_KEY:
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
if OPENAI_BASE_URL:
    os.environ["OPENAI_BASE_URL"] = OPENAI_BASE_URL

PROXY = config_data.get("PROXY")
MODELS = config_data.get("MODELS", {})
BLACKLISTED_STATIC_DOMAINS = config_data.get("BLACKLISTED_STATIC_DOMAINS", [])
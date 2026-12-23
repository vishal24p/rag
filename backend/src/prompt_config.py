"""Read application-owned prompts from the backend YAML file."""

from pathlib import Path

import yaml

_PROMPT_FILE = Path(__file__).resolve().parents[1] / "prompts" / "prompts.yaml"
_PROMPTS = yaml.safe_load(_PROMPT_FILE.read_text(encoding="utf-8"))


def prompt_text(*keys: str) -> str:
    value = _PROMPTS
    for key in keys:
        if not isinstance(value, dict):
            break
        value = value.get(key)
    else:
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError(f"Expected a nonblank prompt at {'.'.join(keys)} in {_PROMPT_FILE}")

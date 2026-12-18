"""Environment configuration for LLM baselines (Step 05).

Values come from (highest precedence first): real environment variables,
then a `.env` file in the repo root, then the defaults below.
`.env` is git-ignored; `.env.example` is the committable template.
No third-party dotenv dependency — a tiny KEY=VALUE parser is enough here.
"""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = ROOT / ".env"


def parse_env_file(path: str | Path) -> dict[str, str]:
    """Parse KEY=VALUE lines; ignore blanks/comments; strip surrounding quotes."""
    values: dict[str, str] = {}
    p = Path(path)
    if not p.exists():
        return values
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


@dataclass(frozen=True)
class LLMConfig:
    api_key: str = ""
    base_url: str = "https://integrate.api.nvidia.com/v1"
    model_a: str = "qwen2.5:7b-instruct-q4_K_M"
    model_b: str = "google/flan-t5-small"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1024
    timeout_s: float = 60.0
    max_retries: int = 8
    min_interval_s: float = 0.4  # global start spacing across workers; 429s handled by backoff
    workers: int = 4
    sample_per_class: int = 100
    sample_seed: int = 42
    body_max_chars: int = 2000

    @property
    def chat_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    @property
    def models(self) -> tuple[str, str]:
        return (self.model_a, self.model_b)

    def validate(self, require_key: bool = True) -> None:
        if require_key and not self.api_key:
            raise ValueError(
                "NVIDIA_API_KEY is empty. Copy .env.example to .env and set "
                "NVIDIA_API_KEY=nvapi-... (free key from build.nvidia.com)."
            )
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError(f"NVIDIA_BASE_URL must be an http(s) URL, got {self.base_url!r}")
        if not self.model_a or not self.model_b:
            raise ValueError("LLM_MODEL_A and LLM_MODEL_B must both be set")
        if self.sample_per_class < 1 or self.body_max_chars < 1:
            raise ValueError("LLM_SAMPLE_PER_CLASS and LLM_BODY_MAX_CHARS must be >= 1")

    @classmethod
    def from_env(cls, env_file: str | Path = DEFAULT_ENV_FILE) -> "LLMConfig":
        merged = {**parse_env_file(env_file), **os.environ}
        get = lambda k, d: merged.get(k, d)  # noqa: E731
        return cls(
            api_key=get("NVIDIA_API_KEY", ""),
            base_url=get("NVIDIA_BASE_URL", cls.base_url),
            model_a=get("LLM_MODEL_A", cls.model_a),
            model_b=get("LLM_MODEL_B", cls.model_b),
            temperature=float(get("LLM_TEMPERATURE", cls.temperature)),
            top_p=float(get("LLM_TOP_P", cls.top_p)),
            max_tokens=int(get("LLM_MAX_TOKENS", cls.max_tokens)),
            timeout_s=float(get("LLM_TIMEOUT_S", cls.timeout_s)),
            max_retries=int(get("LLM_MAX_RETRIES", cls.max_retries)),
            min_interval_s=float(get("LLM_MIN_INTERVAL_S", cls.min_interval_s)),
            workers=int(get("LLM_WORKERS", cls.workers)),
            sample_per_class=int(get("LLM_SAMPLE_PER_CLASS", cls.sample_per_class)),
            sample_seed=int(get("LLM_SAMPLE_SEED", cls.sample_seed)),
            body_max_chars=int(get("LLM_BODY_MAX_CHARS", cls.body_max_chars)),
        )

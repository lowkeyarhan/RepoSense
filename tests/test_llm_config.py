"""Unit tests for src/llm_config.py — run: .venv/bin/python -m unittest tests.test_llm_config -v"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from llm_config import LLMConfig, parse_env_file  # noqa: E402


class TestParseEnvFile(unittest.TestCase):
    def test_comments_quotes_and_blanks(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ".env"
            p.write_text('# comment\n\nKEY=value\nQUOTED="a b"\nNOEQUALS\nEMPTY=\n')
            self.assertEqual(parse_env_file(p), {"KEY": "value", "QUOTED": "a b", "EMPTY": ""})

    def test_missing_file_is_empty_dict(self):
        self.assertEqual(parse_env_file("/nonexistent/.env"), {})


class TestLLMConfig(unittest.TestCase):
    def _write_env(self, root: Path, text: str) -> Path:
        p = root / ".env"
        p.write_text(text)
        return p

    def test_defaults_from_env_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write_env(Path(d), "NVIDIA_API_KEY=nvapi-test\nLLM_MODEL_A=qwen/qwen2.5-7b-instruct\n")
            with patch.dict(os.environ, {}, clear=True):
                cfg = LLMConfig.from_env(p)
            self.assertEqual(cfg.api_key, "nvapi-test")
            self.assertEqual(cfg.model_a, "qwen/qwen2.5-7b-instruct")
            self.assertEqual(cfg.model_b, "google/flan-t5-small")
            self.assertEqual(cfg.chat_url, "https://integrate.api.nvidia.com/v1/chat/completions")
            cfg.validate()  # must not raise

    def test_real_env_overrides_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write_env(Path(d), "NVIDIA_API_KEY=file-key\nLLM_TEMPERATURE=0.7\n")
            with patch.dict(os.environ, {"NVIDIA_API_KEY": "env-key"}, clear=True):
                cfg = LLMConfig.from_env(p)
            self.assertEqual(cfg.api_key, "env-key")
            self.assertEqual(cfg.temperature, 0.7)

    def test_missing_key_fails_validation_only_for_hosted(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write_env(Path(d), "LLM_PROVIDER_A=nim\nLLM_BASE_URL=https://example.test/v1\n")
            with patch.dict(os.environ, {}, clear=True):
                cfg = LLMConfig.from_env(p)
            with self.assertRaises(ValueError):
                cfg.validate()
            cfg.validate(require_key=False)  # ok without key when not required
            # local-only providers need no key at all
            local = LLMConfig(provider_a="ollama", provider_b="transformers")
            local.validate()

    def test_provider_routing_and_aliases(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write_env(Path(d), "NVIDIA_API_KEY=legacy-key\n")
            with patch.dict(os.environ, {"LLM_PROVIDER_A": "nim"}, clear=True):
                cfg = LLMConfig.from_env(p)
            self.assertEqual(cfg.api_key, "legacy-key")  # NVIDIA_* alias still works
            self.assertEqual(cfg.chat_url_for("nim"), "https://integrate.api.nvidia.com/v1/chat/completions")
            self.assertEqual(cfg.chat_url_for("ollama"), "http://localhost:11434/v1/chat/completions")
            self.assertIsNone(cfg.chat_url_for("transformers"))
            with self.assertRaises(ValueError):
                LLMConfig(provider_a="bogus").validate(require_key=False)

    def test_repo_env_example_parses(self):
        root = Path(__file__).resolve().parent.parent
        cfg = LLMConfig.from_env(root / ".env.example")
        self.assertEqual(cfg.models, ("qwen2.5:7b-instruct-q4_K_M", "google/flan-t5-small"))
        self.assertEqual(cfg.sample_per_class, 100)
        self.assertEqual(cfg.workers, 4)
        self.assertEqual(cfg.providers, ("ollama", "transformers"))


if __name__ == "__main__":
    unittest.main()

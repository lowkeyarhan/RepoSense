"""Unit tests for reposense/models/llm_baselines.py (no network) — run: .venv/bin/python -m unittest tests.test_llm_baselines -v"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from reposense.models.llm_baselines import (  # noqa: E402
    RESPONSE_FIELDS, NIMClient, RateLimiter, build_prompt,
    client_for_model, evaluate_model, parse_label,
)
from reposense.llm_config import LLMConfig  # noqa: E402


class TestPromptAndParse(unittest.TestCase):
    def test_prompt_contract_and_truncation(self):
        p = build_prompt("T", "x" * 5000, body_max_chars=100)
        self.assertTrue(p.startswith("You are a GitHub issue classification system."))
        self.assertIn("Classify the following issue into exactly ONE category:", p)
        self.assertIn("Return ONLY the category name. Do not explain.", p)
        self.assertIn("Issue title:\nT", p)
        self.assertIn("[truncated]", p)
        self.assertTrue(p.rstrip().endswith("Category:"))

    def test_prompt_exact_template(self):
        expected = (
            "You are a GitHub issue classification system.\n\n"
            "Classify the following issue into exactly ONE category:\n\n"
            "1. bug\n2. feature\n3. question\n4. documentation\n\n"
            "Definitions:\n"
            "- bug: Something is broken or behaving incorrectly.\n"
            "- feature: A request for new functionality or enhancement.\n"
            "- question: A request for help, clarification or information.\n"
            "- documentation: An issue related to missing, incorrect or improved documentation.\n\n"
            "Return ONLY the category name. Do not explain.\n\n"
            "Issue title:\nMy Title\n\n"
            "Issue description:\nMy Body\n\n"
            "Category:"
        )
        self.assertEqual(build_prompt("My Title", "My Body"), expected)

    def test_parse_label_cases(self):
        cases = {
            "bug": ("bug", "exact"),
            " Bug. ": ("bug", "exact"),
            "**feature**": ("feature", "exact"),
            "Feature / Enhancement": ("feature", "exact"),
            "Category: question": ("question", "exact"),
            "<think>maybe bug</think>documentation": ("documentation", "exact"),
            "": (None, "empty"),
            "   ": (None, "empty"),
            "I cannot classify this": (None, "invalid"),
            "bug or feature?": (None, "ambiguous"),
            "This looks like a question about installation": ("question", "fallback_single_label"),
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(parse_label(raw), expected)


class _FakeResp:
    def __init__(self, status_code=200, content="bug", text=""):
        self.status_code = status_code
        self._content = content
        self.text = text

    def json(self):
        return {"choices": [{"message": {"content": self._content}, "finish_reason": "stop"}]}


class _FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers})
        return self.responses.pop(0)


def _cfg(**kw):
    base = {"api_key": "nvapi-test", "min_interval_s": 0.0, "max_retries": 2}
    return LLMConfig(**{**base, **kw})


class TestClient(unittest.TestCase):
    def test_success_payload_and_headers(self):
        sess = _FakeSession([_FakeResp(content="bug")])
        client = NIMClient(_cfg(), session=sess, sleep=lambda s: None, clock=lambda: 0.0)
        out = client.complete("prompt", "qwen/qwen2.5-7b-instruct")
        self.assertEqual(out["raw_output"], "bug")
        self.assertEqual(sess.calls[0]["url"], "https://integrate.api.nvidia.com/v1/chat/completions")
        self.assertEqual(sess.calls[0]["headers"]["Authorization"], "Bearer nvapi-test")
        self.assertEqual(sess.calls[0]["json"]["model"], "qwen/qwen2.5-7b-instruct")

    def test_client_for_model_routing(self):
        cfg = _cfg()
        ollama_client = client_for_model(cfg, "mimo-v2.6:9b", "ollama")
        self.assertEqual(ollama_client.chat_url, "http://localhost:11434/v1/chat/completions")
        self.assertEqual(ollama_client.api_key, "ollama")
        nim_client = client_for_model(cfg, "some/hosted-model", "nim")
        self.assertEqual(nim_client.chat_url, "https://integrate.api.nvidia.com/v1/chat/completions")
        self.assertEqual(nim_client.api_key, "nvapi-test")
        with self.assertRaises(ValueError):
            client_for_model(cfg, "google/flan-t5-small", "transformers")

    def test_retry_on_429_then_success(self):
        sess = _FakeSession([_FakeResp(429, text="slow down"), _FakeResp(content="feature")])
        sleeps = []
        client = NIMClient(_cfg(), session=sess, sleep=sleeps.append, clock=lambda: 0.0)
        out = client.complete("p", "m")
        self.assertEqual(out["attempts"], 2)
        self.assertEqual(out["raw_output"], "feature")
        self.assertTrue(sleeps)  # backed off

    def test_non_retryable_raises(self):
        sess = _FakeSession([_FakeResp(401, text="bad key")])
        client = NIMClient(_cfg(), session=sess, sleep=lambda s: None, clock=lambda: 0.0)
        with self.assertRaises(RuntimeError):
            client.complete("p", "m")


class _StubClient:
    def complete(self, prompt, model, max_tokens=None, system=None):
        return {"raw_output": "bug", "finish_reason": "stop", "latency_s": 0.1, "attempts": 1}


class TestRateLimiter(unittest.TestCase):
    def test_spacing_with_fake_clock(self):
        now = [100.0]
        sleeps = []

        def fake_sleep(s):
            sleeps.append(s)
            now[0] += s

        lim = RateLimiter(0.5, sleep=fake_sleep, clock=lambda: now[0])
        lim.wait(); lim.wait(); lim.wait()
        self.assertEqual(sleeps, [0.5, 0.5])


class TestEvaluateResumeAndMetrics(unittest.TestCase):
    def test_parallel_evaluate_each_record_once(self):
        import threading

        class CountingStub:
            def __init__(self):
                self.calls = 0
                self.lock = threading.Lock()

            def complete(self, prompt, model, max_tokens=None, system=None):
                with self.lock:
                    self.calls += 1
                return {"raw_output": "bug", "finish_reason": "stop", "latency_s": 0.1, "attempts": 1}

        sample = pd.DataFrame({
            "id": list(range(1, 9)), "label_id": [0, 1, 2, 3] * 2,
            "label": ["bug", "feature", "question", "documentation"] * 2,
            "title": [f"t{i}" for i in range(8)], "body": [f"b{i}" for i in range(8)],
        })
        with tempfile.TemporaryDirectory() as d:
            stub = CountingStub()
            records = evaluate_model("m/par", sample, stub, _cfg(workers=4, sample_per_class=2), Path(d))
            self.assertEqual(len(records), 8)
            self.assertEqual(stub.calls, 8)
            for rec in records:
                self.assertEqual(list(rec.keys()), list(RESPONSE_FIELDS))
    def test_checkpoint_resume_skips_done(self):
        sample = pd.DataFrame({
            "id": [1, 2], "label_id": [0, 0], "label": ["bug", "bug"],
            "title": ["t1", "t2"], "body": ["b1", "b2"],
        })
        # monkeypatch sample column names expected by evaluate_model (label column present)
        with tempfile.TemporaryDirectory() as d:
            cfg = _cfg(sample_per_class=1, sample_seed=42)
            records = evaluate_model("m/test", sample, _StubClient(), cfg, Path(d))
            self.assertEqual(len(records), 2)
            self.assertEqual(len(list(Path(d).glob("json/*.jsonl"))), 1)
            again = evaluate_model("m/test", sample, _StubClient(), cfg, Path(d))
            self.assertEqual(len(again), 2)  # resumed from checkpoint, no new calls needed

    def test_unified_schema_same_for_both_models(self):
        sample = pd.DataFrame({
            "id": [1, 2], "label_id": [0, 1], "label": ["bug", "feature"],
            "title": ["t1", "t2"], "body": ["b1", "b2"],
        })
        with tempfile.TemporaryDirectory() as d:
            cfg = _cfg(sample_per_class=1, sample_seed=42)
            all_keys = []
            for model in ("vendor/model-a", "other/model-b"):
                records = evaluate_model(model, sample, _StubClient(), cfg, Path(d))
                for rec in records:
                    all_keys.append(list(rec.keys()))
                    self.assertEqual(list(rec.keys()), list(RESPONSE_FIELDS))
                    self.assertNotIn("reasoning_output", rec)
                path = next(Path(d).glob(f"json/*model_{'a' if model.endswith('a') else 'b'}*.jsonl"))
                first = json.loads(path.read_text().splitlines()[0])
                self.assertEqual(list(first.keys()), list(RESPONSE_FIELDS))
            self.assertTrue(all(k == all_keys[0] for k in all_keys))


if __name__ == "__main__":
    unittest.main()

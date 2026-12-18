"""LLM baseline generation harness (Step 05) — predictions only, no scoring.

Runs prompted models from .env (reposense/config.py) over a fixed balanced
validation sample and writes one JSONL file per model under
outputs/predictions/json/ (CSV mirrors in outputs/predictions/csv/). Every record, for every model, uses the exact same
schema (RESPONSE_FIELDS, modeled on the earlier llm_qwen_qwen4...jsonl format):

    id, model, true_label, true_label_id, raw_output,
    parsed_label, parse_status, finish_reason, latency_s, attempts

Scoring/metrics are deliberately NOT computed here (removed by design);
downstream steps can score the JSONL files if needed.

Usage:
    PYTHONPATH=src python -m reposense.models.llm_baselines --smoke   # 1 example/class/model, print raw outputs
    PYTHONPATH=src python -m reposense.models.llm_baselines           # generate predictions for both models (resumable)
"""
import argparse
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from reposense.data.data_loader import PROCESSED, SPLIT_FILES
from reposense.llm_config import LLMConfig
from reposense.data.preprocessing import LABEL_MAPPING

ROOT = Path(__file__).resolve().parent.parent.parent.parent
PROMPT_VERSION = "v2-user-system-prompt"
MAX_TOKENS_FLOOR = 1024  # user-requested higher output-token budget (reasoning models)

# Unified response schema — identical field set/order for both LLMs.
# NOTE: no reasoning field — reasoning_content (if a model emits it) is discarded.
RESPONSE_FIELDS = (
    "id", "model", "true_label", "true_label_id", "raw_output",
    "parsed_label", "parse_status", "finish_reason", "latency_s", "attempts",
)

# Exact user-specified system prompt (placeholders filled per issue).
SYSTEM_PROMPT_TEMPLATE = """You are a GitHub issue classification system.

Classify the following issue into exactly ONE category:

1. bug
2. feature
3. question
4. documentation

Definitions:
- bug: Something is broken or behaving incorrectly.
- feature: A request for new functionality or enhancement.
- question: A request for help, clarification or information.
- documentation: An issue related to missing, incorrect or improved documentation.

Return ONLY the category name. Do not explain.

Issue title:
[ISSUE TITLE]

Issue description:
[ISSUE BODY]

Category:"""

LABEL_NAMES = [k for k in sorted(LABEL_MAPPING, key=LABEL_MAPPING.get)]
ALIASES = {
    "bug": "bug", "bug report": "bug",
    "feature": "feature", "feature / enhancement": "feature",
    "feature/enhancement": "feature", "enhancement": "feature", "feature request": "feature",
    "question": "question",
    "documentation": "documentation", "docs": "documentation", "documentation issue": "documentation",
}
_WORD_TO_LABEL = {"bug": "bug", "feature": "feature", "enhancement": "feature",
                  "question": "question", "documentation": "documentation"}


def build_prompt(title: str, body: str, body_max_chars: int = 2000) -> str:
    """Fill the exact user-specified system prompt template for one issue."""
    title = (title or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    body = (body or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(body) > body_max_chars:
        body = body[:body_max_chars] + "\n[truncated]"
    return SYSTEM_PROMPT_TEMPLATE.replace("[ISSUE TITLE]", title).replace("[ISSUE BODY]", body)


def parse_label(raw: str | None) -> tuple[str | None, str]:
    """Map a raw LLM output to one allowed label, or (None, reason)."""
    if raw is None or not str(raw).strip():
        return None, "empty"
    text = re.sub(r"<think>.*?</think>", "", str(raw), flags=re.S | re.I).strip()
    if "</think>" in text.lower():
        text = text[text.lower().rfind("</think>") + len("</think>"):].strip()
    if not text:
        return None, "empty"

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9 /]", "", s.strip().lower().replace("**", "").replace("`", "")).strip(" .:")

    first_line = next((ln for ln in text.splitlines() if ln.strip()), "")
    candidate = _norm(first_line.split(":")[-1] if _norm(first_line) not in ALIASES else first_line)
    if candidate in ALIASES:
        return ALIASES[candidate], "exact"
    if _norm(first_line) in ALIASES:
        return ALIASES[_norm(first_line)], "exact"

    found = {_WORD_TO_LABEL[m.group(0)] for m in re.finditer(r"\b(bug|feature|enhancement|question|documentation)\b", text.lower())}
    if len(found) == 1:
        return next(iter(found)), "fallback_single_label"
    return None, "ambiguous" if found else "invalid"


class RateLimiter:
    """Thread-safe global pacing: reserves request-start slots min_interval_s apart."""

    def __init__(self, min_interval_s: float, sleep=time.sleep, clock=time.monotonic):
        self.min_interval_s = min_interval_s
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()
        self._next_at = 0.0

    def wait(self):
        if self.min_interval_s <= 0:
            return
        with self._lock:
            now = self._clock()
            start = max(now, self._next_at)
            self._next_at = start + self.min_interval_s
            delay = start - now
        if delay > 0:
            self._sleep(delay)


class NIMClient:
    """Minimal OpenAI-compatible NIM client: pacing + retry/backoff. Session injectable for tests."""

    def __init__(self, cfg: LLMConfig, session=None, sleep=time.sleep, clock=time.monotonic, limiter=None,
                 chat_url: str | None = None, api_key: str | None = None):
        self.cfg = cfg
        self.session = session or requests.Session()
        self._sleep = sleep
        self._clock = clock
        self._last_start = None
        self._limiter = limiter
        self.chat_url = chat_url or cfg.chat_url
        self.api_key = cfg.api_key if api_key is None else api_key

    def _pace(self):
        if self._limiter is not None:
            self._limiter.wait()
            self._last_start = self._clock()
            return
        if self._last_start is not None and self.cfg.min_interval_s > 0:
            wait = self.cfg.min_interval_s - (self._clock() - self._last_start)
            if wait > 0:
                self._sleep(wait)
        self._last_start = self._clock()

    def _retry_sleep(self, resp, attempt: int):
        retry_after = None
        if resp is not None:
            raw = resp.headers.get("Retry-After") if getattr(resp, "headers", None) else None
            try:
                retry_after = float(raw) if raw is not None else None
            except (TypeError, ValueError):
                retry_after = None
        if retry_after is not None:
            self._sleep(min(retry_after, 120.0))
        else:
            self._sleep(min(60.0, 2.0 * (2 ** attempt)) + random.uniform(0, 1))

    def complete(self, prompt: str, model: str, max_tokens: int | None = None,
                 system: str | None = None) -> dict:
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   ([{"role": "user", "content": prompt}] if prompt else [])
        payload = {
            "model": model,
            "messages": messages,
            "temperature": self.cfg.temperature, "top_p": self.cfg.top_p,
            "max_tokens": max_tokens or self.cfg.max_tokens, "stream": False,
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}
        last_error = None
        for attempt in range(self.cfg.max_retries + 1):
            self._pace()
            start = self._clock()
            try:
                resp = self.session.post(self.chat_url, json=payload, headers=headers,
                                         timeout=self.cfg.timeout_s)
            except requests.RequestException as exc:  # network-level, retryable
                last_error = f"{type(exc).__name__}: {exc}"
                resp = None
            if resp is not None and resp.status_code == 200:
                data = resp.json()
                choice = data["choices"][0]
                content = (choice.get("message") or {}).get("content") or ""
                return {"raw_output": content,
                        "finish_reason": choice.get("finish_reason"),
                        "latency_s": round(self._clock() - start, 3), "attempts": attempt + 1}
            if resp is not None:
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"NIM request failed (non-retryable): {last_error}")
            if attempt < self.cfg.max_retries:
                self._retry_sleep(resp, attempt)
        raise RuntimeError(f"NIM request failed after retries: {last_error}")


def client_for_model(cfg: LLMConfig, model: str, provider: str, limiter=None) -> NIMClient:
    """HTTP client routed to the model's provider endpoint (ollama local or nim hosted)."""
    url = cfg.chat_url_for(provider)
    if url is None:
        raise ValueError(
            f"provider {provider!r} is in-process (transformers); no HTTP endpoint. "
            "Use provider 'ollama' or 'nim' for HTTP models."
        )
    key = cfg.api_key if provider.lower() == "nim" else "ollama"  # Ollama ignores auth
    return NIMClient(cfg, limiter=limiter, chat_url=url, api_key=key)


def slugify_model(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def make_record(row_id, model, true_label, true_label_id, result, parsed, status) -> dict:
    """Build one response record in the unified schema (exact fields, exact order)."""
    return {
        "id": int(row_id),
        "model": model,
        "true_label": true_label,
        "true_label_id": int(true_label_id),
        "raw_output": result.get("raw_output", ""),
        "parsed_label": parsed,
        "parse_status": status,
        "finish_reason": result.get("finish_reason"),
        "latency_s": result.get("latency_s", 0.0),
        "attempts": result.get("attempts", 1),
    }


def select_sample(per_class: int, seed: int, split: str = "validation") -> pd.DataFrame:
    """Balanced stratified sample: exactly per_class rows per label, deterministic."""
    path = PROCESSED / SPLIT_FILES[split]
    meta = pd.read_parquet(path, columns=["id", "label_id"])
    rng = np.random.default_rng(seed)
    chosen: set[int] = set()
    for lab in range(4):
        idx = meta.index[meta["label_id"] == lab].to_numpy()
        take = rng.choice(idx, size=per_class, replace=False)
        chosen.update(meta["id"].iloc[take].astype(int).tolist())
    rows = []
    for batch in pq.ParquetFile(path).iter_batches(
            batch_size=20_000, columns=["id", "label_id", "label", "title", "body", "text"]):
        df = batch.to_pandas()
        sel = df[df["id"].isin(chosen)]
        if len(sel):
            rows.append(sel)
    out = pd.concat(rows, ignore_index=True).sort_values(["label_id", "id"]).reset_index(drop=True)
    assert len(out) == per_class * 4, f"expected {per_class * 4} sample rows, got {len(out)}"
    return out


def _load_checkpoint(path: Path) -> dict[int, dict]:
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[int(rec["id"])] = rec
    return done


def evaluate_model(model: str, sample: pd.DataFrame, client: NIMClient,
                   cfg: LLMConfig, predictions_dir: Path) -> list[dict]:
    """Generate predictions for one model on the sample (checkpointed, resumable).

    Writes llm_<model>_<perclass>perclass_seed<seed>.jsonl (+ .csv mirror),
    every record in RESPONSE_FIELDS order regardless of model.
    """
    json_dir = predictions_dir / "json"
    csv_dir = predictions_dir / "csv"
    json_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)
    path = json_dir / f"llm_{slugify_model(model)}_{cfg.sample_per_class}perclass_seed{cfg.sample_seed}.jsonl"
    done = _load_checkpoint(path)
    records = dict(done)
    pending = [row for row in sample.itertuples(index=False) if int(row.id) not in done]

    def run_one(row, cl) -> dict:
        prompt = build_prompt(row.title, row.body, cfg.body_max_chars)
        result = cl.complete("", model, max_tokens=max(cfg.max_tokens, MAX_TOKENS_FLOOR),
                             system=prompt)  # HTTP errors abort; completed rows stay checkpointed
        parsed, status = parse_label(result["raw_output"])
        return make_record(row.id, model, row.label, row.label_id, result, parsed, status)

    with path.open("a", encoding="utf-8") as fh:
        write_lock = threading.Lock()

        def write(rec):
            with write_lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            records[int(rec["id"])] = rec

        if cfg.workers <= 1 or len(pending) <= 1:
            for row in pending:
                write(run_one(row, client))
        else:
            limiter = RateLimiter(cfg.min_interval_s)
            local = threading.local()

            def get_client():
                if not isinstance(client, NIMClient):
                    return client  # injected stub/fake: shared as-is
                cl = getattr(local, "client", None)
                if cl is None:  # requests.Session is not thread-safe; one per worker thread
                    cl = NIMClient(cfg, limiter=limiter, chat_url=client.chat_url, api_key=client.api_key)
                    local.client = cl
                return cl

            def task(row):
                rec = run_one(row, get_client())
                write(rec)
                return rec

            executor = ThreadPoolExecutor(max_workers=cfg.workers)
            try:
                futures = [executor.submit(task, row) for row in pending]
                for i, fut in enumerate(as_completed(futures), 1):
                    fut.result()  # first HTTP error aborts; checkpoint keeps finished rows
                    if i % 50 == 0:
                        print(f"  {model}: {len(done) + i}/{len(sample)} records")
            except BaseException:
                executor.shutdown(wait=False, cancel_futures=True)
                raise
            executor.shutdown(wait=True)
    ordered = [records[int(i)] for i in sample["id"]]
    pd.DataFrame(ordered, columns=list(RESPONSE_FIELDS)).to_csv(
        csv_dir / path.name.replace(".jsonl", ".csv"), index=False)
    return ordered


def smoke_test(cfg: LLMConfig, client: NIMClient | None = None) -> list[dict]:
    """One example per class through each model; unified-schema records for inspection."""
    cfg.validate()
    sample = select_sample(1, cfg.sample_seed)
    out = []
    for model, provider in zip(cfg.models, cfg.providers):
        cl = client or client_for_model(cfg, model, provider)
        for row in sample.itertuples(index=False):
            prompt = build_prompt(row.title, row.body, cfg.body_max_chars)
            res = cl.complete("", model, max_tokens=max(cfg.max_tokens, MAX_TOKENS_FLOOR), system=prompt)
            parsed, status = parse_label(res["raw_output"])
            rec = make_record(row.id, model, row.label, row.label_id, res, parsed, status)
            out.append(rec)
            print(f"[{model}] true={row.label} parsed={parsed} ({status}, {res['latency_s']}s) raw={res['raw_output'][:120]!r}")
    return out


def generate_predictions(cfg: LLMConfig, client: NIMClient | None = None, only: str | None = None) -> dict:
    """Generate prediction JSONL for the configured models (or only A/B) on the same fixed sample."""
    cfg.validate()
    predictions_dir = ROOT / "outputs/predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    sample = select_sample(cfg.sample_per_class, cfg.sample_seed)
    (predictions_dir / "json").mkdir(parents=True, exist_ok=True)
    sample_path = predictions_dir / "json" / f"llm_sample_{cfg.sample_per_class}perclass_seed{cfg.sample_seed}.json"
    sample_path.write_text(json.dumps(
        {"per_class": cfg.sample_per_class, "seed": cfg.sample_seed, "split": "validation",
         "ids": [int(i) for i in sample["id"]],
         "labels_by_id": {str(int(r.id)): r.label for r in sample.itertuples(index=False)}}, indent=2),
        encoding="utf-8")
    pairs = list(zip(cfg.models, cfg.providers))
    if only == "A":
        pairs = pairs[:1]
    elif only == "B":
        pairs = pairs[1:]
    files = {}
    for model, provider in pairs:
        cl = client or client_for_model(cfg, model, provider)
        records = evaluate_model(model, sample, cl, cfg, predictions_dir)
        files[model] = {"jsonl": f"llm_{slugify_model(model)}_{cfg.sample_per_class}perclass_seed{cfg.sample_seed}.jsonl",
                        "n": len(records)}
        print(f"{model}: {len(records)} records -> outputs/predictions/{files[model]['jsonl']}")
    return {"models": [m for m, _ in pairs], "providers": [p for _, p in pairs], "prompt_version": PROMPT_VERSION,
            "response_fields": list(RESPONSE_FIELDS),
            "sample": {"split": "validation", "per_class": cfg.sample_per_class,
                       "seed": cfg.sample_seed, "n": len(sample)},
            "files": files}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="1 example/class/model, print raw outputs")
    ap.add_argument("--only", choices=["A", "B"], default=None, help="generate only model A or B")
    args = ap.parse_args()
    cfg = LLMConfig.from_env()
    if args.smoke:
        smoke_test(cfg)
    else:
        generate_predictions(cfg, only=args.only)


if __name__ == "__main__":
    main()

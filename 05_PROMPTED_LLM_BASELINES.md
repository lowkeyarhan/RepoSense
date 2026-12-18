# Step 05: Prompted LLM Baselines

## Goal

Evaluate prompted instruction-following models as comparison baselines. These are not fine-tuned on the RepoSense dataset.

## Models (final decision, 2026-12-18: local inference)

Run locally on the target MacBook Pro M2 Pro (16GB unified memory). No external API:

- Primary: Qwen2.5-7B-Instruct, GGUF Q4_K_M via Ollama (`qwen2.5:7b-instruct-q4_K_M`, ~4.5GB, Metal GPU)
- Secondary: FLAN-T5-Small via Hugging Face Transformers (local, MPS/CPU)

Proposal originally listed Qwen2.5-3B-Instruct + FLAN-T5-Small. The 7B Qwen is a documented size bump (fits 16GB with headroom, stronger single-label instruction following); `qwen2.5:3b-instruct-q4_K_M` (~2GB) is the recorded exact-proposal fallback.

Cloud/NIM alternatives evaluated and rejected with evidence (2026-12-16): Gemma NIM ids return 404 "function not found for account" for this API key; Laguna-XS-2.1 is 33B total/20GB Q4 (maker recommends 36GB RAM) — exceeds 16GB; MiniMax-M3.1-Flash is 428B total (~252GB weights) — cloud/datacenter only; Qwen4-35B-A3B is a reasoning model (empty content observed, latency drift, per-function 429 throttling under sustained calls).

Confirm model availability, licensing, runtime compatibility, and exact model identifiers/tags before implementation. Do not silently replace these models; document any substitution and its reason.

## Important distinction

A prompted baseline receives an instruction and an issue title/body, then returns one of the four labels. It is not the same as supervised fine-tuning.

## Prompt requirements

The prompt must:

- Define the four allowed categories clearly.
- Explain that only one category must be returned.
- Include concise category definitions.
- Provide a strict output format, ideally a single label and nothing else.
- Tell the model not to invent a fifth category.

Example prompt structure:

```text
Classify this GitHub issue into exactly one category:
Bug, Feature / Enhancement, Question, Documentation.

Use the issue title and description. Return only the category label.

Title: ...
Description: ...
Category:
```

Refine category definitions using the dataset's documented label semantics. Do not invent definitions that conflict with the dataset.

## Tasks

1. Implement a shared prompt template.
2. Run a tiny smoke test and inspect outputs.
3. Parse outputs robustly into the four allowed labels.
4. Track invalid outputs, empty outputs, and parsing failures.
5. Evaluate on a reproducible validation sample first.
6. If compute permits, evaluate on a larger fixed sample. Clearly disclose the sample size and sampling method.
7. Use the exact same examples when comparing prompted models.
8. Do not send private or sensitive issue content to an external API without authorization. Prefer local inference for the planned setup.

## Compute notes

Run sequentially and monitor memory on the M2 Pro (16GB). Ollama serves Qwen with Metal GPU acceleration (keep the model loaded between calls; cap context/body length as in `src/llm_config.py`). FLAN-T5-Small runs via Transformers on MPS/CPU. No network/API key needed and no issue data leaves the machine. Use the exact same fixed validation sample, system prompt, and unified JSONL response schema for both local models, and score them against the classical same-sample predictions from Step 04 artifacts.

## Metrics

Report Macro-F1, per-class precision/recall/F1, accuracy, weighted-F1, invalid-output rate, and inference latency. Clearly label sample-based results; do not compare them directly with full-test results without qualification.

## Deliverables

- Prompt template/config
- `notebooks/` experiment notebook or script
- Reusable inference/evaluation code
- Saved raw outputs and parsed predictions under `results/predictions/`
- Metrics and experiment notes

## Acceptance checks

- Only the four target labels are accepted.
- Parsing failures are counted, not silently discarded.
- The evaluated examples and sample seed are recorded.
- No test-set tuning occurs.
- Results clearly distinguish zero-shot/prompted evaluation from fine-tuned classification.

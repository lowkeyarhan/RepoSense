# Step 05: Prompted LLM Baselines

## Goal

Evaluate prompted instruction-following models as comparison baselines. These are not fine-tuned on the RepoSense dataset.

## Models (final decision, 2026-12-18: local inference)

Run locally on the target MacBook Pro M2 Pro (16GB unified memory). No external API:

- Primary: MiMo-V2.6-Distill-Qwen-9B via Ollama (`mimo-v2.6:9b`, smallest tag, ~6.6–8.7GB by quantization, 256K context)
- Secondary: Ornith-1.5-9B via Ollama (`ornith-1.5:9b`, smallest tag, ~6.6GB, 256K context)

Both are 9B thinking-capable instruct models served locally by Ollama (Metal GPU); run sequentially so only one ~7–9GB model is loaded at a time on the 16GB machine. Proposal originally listed Qwen2.5-3B-Instruct + FLAN-T5-Small; an interim Qwen2.5-7B + FLAN-T5 decision was superseded by this user choice on 2026-12-18. Model installation/pulling is done by the user (not by agents) due to bandwidth constraints.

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

Run sequentially and monitor memory on the M2 Pro (16GB). Ollama serves both models locally with Metal GPU acceleration (keep one model loaded at a time; cap context/body length as in `src/llm_config.py`). No network/API key needed for local providers and no issue data leaves the machine. Use the exact same fixed validation sample, system prompt, and unified JSONL response schema for both local models, and score them against the classical same-sample predictions from Step 04 artifacts. Providers remain configurable per model in `.env` (`ollama` | `transformers` | `nim`), so either model can be switched back to a hosted endpoint by changing its provider + model id + key.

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

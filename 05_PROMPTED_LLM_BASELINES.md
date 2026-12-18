# Step 05: Prompted LLM Baselines

## Goal

Evaluate prompted instruction-following models as comparison baselines. These are not fine-tuned on the RepoSense dataset.

## Models from the project proposal

- Qwen2.5-3B-Instruct
- FLAN-T5-Small

Confirm model availability, licensing, runtime compatibility, and exact model identifiers before implementation. Do not silently replace proposal models; document any substitution and its reason.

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

Qwen2.5-3B-Instruct may be run locally using an appropriate quantized Ollama model if supported. Confirm the actual model tag and quantization. FLAN-T5-Small may be run through Transformers. Run sequentially and monitor memory.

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

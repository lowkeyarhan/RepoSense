# Step 06: DistilBERT Fine-Tuning

## Goal

Fine-tune `distilbert-base-uncased` for the four RepoSense issue categories. This is the project's primary supervised neural model.

## Prerequisites

- Steps 01–03 complete.
- Label mapping fixed and shared.
- Training and validation data prepared.
- Baseline pipeline working.
- PyTorch device availability checked.

## Important terminology

DistilBERT is already a pretrained language model. In this project, we add a sequence-classification head and **fine-tune** it on labelled GitHub issues. We are not pretraining a language model from scratch.

## Tasks

### 1. Load tokenizer and model

Use Hugging Face Transformers:

- Tokenizer: `distilbert-base-uncased`
- Model: `AutoModelForSequenceClassification`
- Set `num_labels=4`.
- Configure `id2label` and `label2id` from the shared label mapping.

### 2. Tokenize inputs

- Use the exact title/body input format from Step 03.
- Choose a maximum sequence length based on observed length distributions and hardware constraints.
- Truncate consistently.
- Use dynamic padding where practical.
- Record the chosen maximum length and the percentage of examples truncated.

### 3. Configure training

Start with conservative settings suitable for 16 GB unified memory:

- Small per-device batch size.
- Gradient accumulation if needed.
- A modest number of epochs.
- Learning-rate scheduler and warmup if appropriate.
- Weight decay.
- Fixed random seed.
- Early stopping or best-checkpoint selection based on validation Macro-F1.

Do not blindly copy settings from a GPU server tutorial. Measure on the actual Mac.

### 4. Device handling

- Try Apple's MPS backend where supported.
- Confirm the model and tensors are on the intended device.
- If unsupported operations or memory errors occur, use CPU or reduce batch size/sequence length.
- Do not claim GPU acceleration unless verified.
- Run one training experiment at a time.

### 5. Class imbalance

The dataset is imbalanced. First establish an unweighted result. Then, if needed, test a justified class-weighted loss or another imbalance strategy using training data only. Compare on validation Macro-F1. Do not oversample validation or test data.

### 6. Training and checkpointing

- Evaluate on validation data after each epoch.
- Save the best checkpoint according to validation Macro-F1.
- Save tokenizer, model config, label mapping, and training configuration.
- Log loss and metrics per epoch.
- Ensure checkpoints can be reloaded for inference.

### 7. Scale up carefully

Start with a stratified subset to debug the complete pipeline. Then increase training size in stages. Record exact row counts for every run. Full 1.27M-row fine-tuning may be impractical on 16 GB unified memory; do not promise it until a measured pilot indicates feasibility.

## Suggested outputs

```text
models/distilbert/
├── config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
├── special_tokens_map.json
└── training_config.json
```

Actual filenames may vary by Transformers version and save method.

## Deliverables

- `notebooks/04_distilbert_experiments.ipynb`
- `src/train_distilbert.py`
- Best validation checkpoint
- Training logs and configuration
- Validation metrics and loss curves

## Acceptance checks

- Model outputs exactly four logits per example.
- Label IDs map back to the correct class names.
- Training and validation data are separate.
- Best checkpoint is selected using validation Macro-F1.
- Checkpoint reloads and predicts successfully.
- Training run is reproducible to the extent supported by the hardware/software stack.

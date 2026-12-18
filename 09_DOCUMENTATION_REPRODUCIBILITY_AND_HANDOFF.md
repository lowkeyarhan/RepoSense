# Step 09: Documentation, Reproducibility, and Final Handoff

## Goal

Make RepoSense understandable, demonstrable, and reproducible by a teammate, evaluator, or future developer.

## Tasks

### 1. Complete the root README

Include:

- Project overview and four categories
- Dataset source and citation/attribution
- Repository structure
- Environment setup
- Dataset download/extraction instructions
- Preprocessing command
- Baseline training commands
- DistilBERT fine-tuning command
- Evaluation command
- Streamlit launch command
- Final metrics and limitations

### 2. Record experiment configurations

For each run, record:

- Run ID
- Date
- Model and model version
- Dataset split and row counts
- Sampling seed
- Preprocessing version
- Hyperparameters
- Hardware/device
- Package versions
- Metrics
- Checkpoint path

Store machine-readable configs and metrics where possible.

### 3. Check repository hygiene

- Add `.venv/`, cache files, large temporary files, and local secrets to `.gitignore`.
- Do not commit API keys, tokens, credentials, or private data.
- Decide whether large datasets and model checkpoints should be excluded from Git and stored separately.
- Keep scripts and configuration files in Git.
- Make sure paths are relative to the project root or configured centrally.

### 4. Verify a clean run

Follow the README from a fresh terminal:

1. Create/activate environment.
2. Install dependencies.
3. Download data.
4. Run preprocessing.
5. Load saved model.
6. Run evaluation if appropriate.
7. Launch app.

Document any manual steps or limitations.

### 5. Prepare academic reporting

Report:

- Problem statement
- Dataset and class imbalance
- Preprocessing choices
- Baseline methods
- DistilBERT fine-tuning setup
- Evaluation protocol
- Macro-F1 and per-class metrics
- Error analysis
- Hardware constraints
- Limitations and future work

Clearly distinguish measured results from targets or expectations.

## Deliverables

- Complete root `README.md`
- `.gitignore`
- Experiment configurations and logs
- Final report assets
- Reproduction checklist

## Final acceptance checks

A teammate who has not built the project can follow the README, understand the pipeline, reproduce the documented steps within the stated hardware limits, and run the application.

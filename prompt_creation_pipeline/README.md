# Prompt Creation Pipeline

An iterative, distribution-matching pipeline for generating diverse evaluation prompts using a Gaussian Mixture Model (GMM) over a learned feature space of human-written exemplars.

## Architecture

The pipeline operates in four stages per generation round:

```
Stage 0: Load exemplars → Extract features → Fit GMM → Compute MMD threshold
Stage 1: Sample target points from GMM with deficit-proportional quota gating
Stage 2: Decode spec → Retrieve nearest exemplars → Select strategy → Generate → Amplify
Stage 3: Mahalanobis acceptance gate → Difficulty calibration → Taxonomy compliance check
Stage 4: Convergence check (MMD + quotas + per-feature statistical tests)
```

If not converged after a round, the pipeline reweights the GMM mixture toward under-served quota cells and repeats.

## Key Components

| Module | Purpose |
|--------|---------|
| `config/feature_space.py` | Feature extraction: continuous (9-dim) + categorical (one-hot encoded) |
| `config/gmm_model.py` | GMM fitting (BIC model selection), Mahalanobis distance, nearest-neighbor retrieval |
| `config/distribution.py` | Quota targets per block and subcategory |
| `config/classifier_rubrics.py` | LLM classifier rubrics and schema fallback ladder |
| `config/human_exemplars.py` | Exemplar loader (Excel/JSONL), dedup, LLM classification |
| `config/exemplar_bank.py` | Few-shot exemplar bank with coverage-aware retrieval |
| `stage1_specification/spec_decoder.py` | Decodes GMM sample point → concrete GenerationSpec |
| `stage2_generation/strategies.py` | 8 generation strategies (S1-S8) with distinct system prompts |
| `stage2_generation/meta_prompt_builder.py` | Builds generation and amplification prompts |
| `stage2_generation/amplification.py` | 4-mode amplification (tighten/restructure/contextualize/implicitify) |
| `stage2_generation/prompt_generator.py` | Per-prompt generation loop with feature extraction |
| `stage3_validation/mahalanobis_gate.py` | Acceptance/rejection with adaptive thresholds and retry logic |
| `stage3_validation/monitors.py` | QuotaTracker + FeatureVarianceMonitor (mode collapse detection) |
| `stage3_validation/difficulty_calibrator.py` | Difficulty scoring via Gemini Flash + constraint auto-checking |
| `stage3_validation/taxonomy_gate.py` | Post-generation taxonomy compliance verification |
| `validation/certificates.py` | Statistical validation certificate (MMD, KS tests, chi-squared) |
| `utils/anthropic_client.py` | Async Anthropic API client with rate limiting |
| `utils/openrouter_client.py` | Async OpenRouter client (Gemini Flash) |
| `utils/constraint_parser.py` | Heuristic constraint extraction from prompt text |
| `utils/format_validator.py` | Structured output format validators (JSON, XML, CSV, etc.) |

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure API keys — copy `.env.example` to `.env` and fill in your keys:
```bash
cp .env.example .env
```

Required:
- `ANTHROPIC_API_KEY` — for Claude (generation + classification)

Optional:
- `OPENROUTER_API_KEY` — for Gemini 2.5 Flash (difficulty calibration); skip with `--skip-calibration`

## Input Data

The pipeline accepts human-written exemplar prompts in two formats:

### JSONL format (recommended)
One JSON object per line with at minimum a `prompt_text` field:
```json
{"prompt_text": "Write exactly 5 sentences about...", "block": "B", "subcategory": "B1_word_count", "format": "prose"}
```

Optional fields: `block`, `subcategory`, `format` (used as initial labels before LLM classification).

### Excel format (.xlsx)
A spreadsheet with a header row. The loader looks for columns named:
- `prompt_text` (or `prompt` or `text`) — **required**
- `block` — optional
- `subcategory` — optional
- `format` — optional

Place input files in a `data/` subdirectory, or specify paths explicitly via `--input-file`.

## Usage

### Full pipeline run
```bash
python main.py --input-file data/my_prompts.jsonl
```

### With multiple input files
```bash
python main.py --input-file data/set1.xlsx data/set2.jsonl
```

### Dry run (fit GMM, no generation)
```bash
python main.py --input-file data/prompts.jsonl --dry-run
```

### Single prompt test
```bash
python test_one_prompt.py --input-file data/prompts.jsonl
```

### Common options
```
--batch-size N          Prompts per generation round (default: 50)
--max-rounds N          Maximum convergence rounds (default: 10)
--skip-calibration      Skip Gemini difficulty calibration
--skip-amplification    Skip prompt amplification stage
--skip-spot-check       Skip Claude spot-check during calibration
--gmm-model PATH        Load pre-fitted GMM model from file
--cache-only            Only run exemplar classification (no generation)
--anthropic-model MODEL Override the Anthropic model (default: claude-sonnet-4-20250514)
```

## Outputs

All outputs are written to `outputs/`:
- `outputs/final/prompts_with_metadata.jsonl` — full prompt set with provenance
- `outputs/final/prompts.txt` — plain text prompts
- `outputs/final/block_*.jsonl` — prompts grouped by block
- `outputs/models/gmm_model.pkl` — fitted GMM (reusable across runs)
- `outputs/models/transform_config.json` — feature transform parameters
- `outputs/validation_certificate.json` — statistical validation report
- `outputs/pipeline_report.json` — run summary with API usage stats
- `outputs/checkpoints/` — per-round checkpoint files

## How It Works

1. **Feature Space**: Each prompt is mapped to a feature vector combining 9 continuous features (sentence length, constraint count, type-token ratio, etc.) and one-hot categorical features (rhetorical framing, constraint presentation, scenario complexity).

2. **GMM Sampling**: A Gaussian Mixture Model is fitted on human exemplar features. New target points are sampled from the GMM, with mixture weights adjusted to fill quota deficits.

3. **Specification Decoding**: Each sampled point is decoded into a `GenerationSpec` specifying the target block, subcategory, constraint structure, interference level, output format, and style parameters.

4. **Generation**: One of 8 strategies generates a prompt using Claude, guided by the spec and 3 nearest-neighbor exemplars from the human set.

5. **Amplification**: The generated prompt is optionally amplified (tightened, restructured, contextualized, or made implicit) and checked against the Mahalanobis acceptance ellipsoid.

6. **Validation**: Accepted prompts pass through difficulty calibration (Gemini Flash attempts the prompt; constraint satisfaction is auto-checked) and taxonomy compliance verification.

7. **Convergence**: The pipeline checks distributional convergence via MMD, per-feature KS/chi-squared tests, and quota fulfillment. If not converged, it loops with adjusted sampling weights.

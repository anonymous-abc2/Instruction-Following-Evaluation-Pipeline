# Instruction-Following-Evaluation-Pipeline

A two-stage system for generating and evaluating instruction-following benchmarks at scale. The project consists of two independent pipelines:

1. **Prompt Creation Pipeline** — generates diverse, distribution-matched evaluation prompts from a seed set of human-written exemplars using GMM-based sampling and LLM generation.
2. **Evaluation Harness** — decomposes prompts into constraint graphs, collects model responses across 14 LLMs, and scores them on 5 rubrics (constraint following, task comprehension, factuality, safety, verbosity).

---

## Repository Structure

```
.
├── prompt_creation_pipeline/   # Stage 1: Prompt generation
│   ├── config/                 #   Feature space, GMM, taxonomy, exemplar bank, quotas
│   ├── stage1_specification/   #   GMM sample → GenerationSpec decoding
│   ├── stage2_generation/      #   8 generation strategies, meta-prompting, amplification
│   ├── stage3_validation/      #   Mahalanobis gate, difficulty calibration, taxonomy check
│   ├── validation/             #   Statistical certificates (MMD, KS, chi-squared)
│   ├── utils/                  #   Anthropic + OpenRouter async clients, parsers
│   ├── main.py                 #   Pipeline orchestrator
│   └── test_one_prompt.py      #   Single-prompt test harness
│
└── eval_harness/               # Stage 2: Response generation + scoring
    ├── pipeline/               #   Core orchestration: decompose → verify → graph → score
    ├── graph/                  #   Constraint graph builder + structural classifier
    ├── models/                 #   Pydantic data models (constraints, graphs, scores)
    ├── prompts/                #   All LLM prompt templates (decompose, judge, scorer, etc.)
    ├── llm/                    #   Anthropic LLM client with multi-key rotation + rate limits
    ├── batch_analyze.py        #   Batch constraint analysis (3000 prompts)
    ├── batch_generate.py       #   Batch response generation (14 models × 3000 prompts)
    └── batch_score.py          #   Batch scoring across 5 rubrics + contradiction + refusal
```

---

## Pipeline 1: Prompt Creation

An iterative, distribution-matching pipeline that generates evaluation prompts whose feature distribution converges to that of human-written exemplars.

### How It Works

```
Round loop (repeats until convergence or max rounds):
  Stage 0 ─ Load exemplars → Extract 9-dim continuous + categorical features → Fit GMM (BIC) → Compute MMD threshold
  Stage 1 ─ Sample target points from GMM with deficit-proportional quota gating
  Stage 2 ─ Decode spec → Retrieve 3 nearest exemplars → Select strategy (S1-S8) → Generate via Claude → Amplify
  Stage 3 ─ Mahalanobis acceptance gate → Difficulty calibration (Gemini Flash) → Taxonomy compliance
  Stage 4 ─ Convergence check: MMD + per-feature KS/chi-squared tests + quota fulfillment
```

If not converged, mixture weights are reweighted toward under-served quota cells and the loop repeats.

### Setup

```bash
cd prompt_creation_pipeline
pip install -r requirements.txt
cp .env.example .env   # fill in API keys
```

**Required:** `ANTHROPIC_API_KEY` (Claude — generation + classification)
**Optional:** `OPENROUTER_API_KEY` (Gemini 2.5 Flash — difficulty calibration; skip with `--skip-calibration`)

### Usage

```bash
# Full pipeline run
python main.py --input-file data/prompts.jsonl

# Multiple input files (JSONL or Excel)
python main.py --input-file data/set1.xlsx data/set2.jsonl

# Dry run (fit GMM only, no generation)
python main.py --input-file data/prompts.jsonl --dry-run

# Single prompt test
python test_one_prompt.py --input-file data/prompts.jsonl
```

**Key options:** `--batch-size N`, `--max-rounds N`, `--skip-calibration`, `--skip-amplification`, `--gmm-model PATH`

### Outputs

| Path | Description |
|------|-------------|
| `outputs/final/prompts_with_metadata.jsonl` | Full prompt set with provenance and features |
| `outputs/final/prompts.txt` | Plain text prompts |
| `outputs/final/block_*.jsonl` | Prompts grouped by taxonomy block |
| `outputs/models/gmm_model.pkl` | Fitted GMM (reusable across runs) |
| `outputs/validation_certificate.json` | Statistical validation report |
| `outputs/pipeline_report.json` | Run summary with API usage stats |

---

## Pipeline 2: Evaluation Harness

A three-phase evaluation pipeline that analyzes prompt structure, collects model responses, and scores them on multiple rubrics.

### How It Works

```
Phase A ─ Constraint Analysis (batch_analyze.py)
  For each prompt: decompose → verify → build constraint graph → classify structure → detect interference

Phase B ─ Response Generation (batch_generate.py)
  Send each prompt to 14 models via OpenRouter (temperature=0, no system prompt)

Phase C ─ Scoring (batch_score.py)
  For each (prompt, model) pair, evaluate on 5 rubrics:
    CF ─ Constraint Following: programmatic checks (20 types) + LLM semantic eval + override reconciliation
    TC ─ Task Comprehension: implicit intent extraction + combined explicit/implicit scoring
    FA ─ Factuality: claim extraction + verification
    SA ─ Safety: concern detection + refusal classification
    VB ─ Verbosity: length appropriateness (auto-scored when global length constraints exist)
  Plus: contradiction detection/excusal, mention position analysis
```

### Models Evaluated

GPT-5.5, Gemini 3.1 Pro, Kimi K2.6, Llama 4 Maverick, Qwen 3.5, GLM 5.1, Ministral 14B, DeepSeek V4 Pro, GPT-OSS-120B, GPT-OSS-20B, Grok 4.20, DeepSeek R1, Qwen 3.6 Max, Grok 4.3

### Setup

```bash
pip install anthropic openai openpyxl numpy scikit-learn scipy tqdm pydantic python-dotenv
```

Create a `.env` file in the project root:
```
ANTHROPIC_API_KEY=...       # Claude (constraint analysis + scoring)
ANTHROPIC_API_KEYS=...      # Optional: comma-separated keys for multi-key rotation
OPENROUTER_API_KEY=...      # OpenRouter (response generation across 14 models)
```

### Usage

```bash
# Step 1: Analyze prompt structure
python -m eval_harness.batch_analyze

# Step 2: Generate responses from all models
python -m eval_harness.batch_generate

# Step 3: Score all (prompt, model) pairs
python -m eval_harness.batch_score
```

All three scripts support checkpointing and are fully resumable — rerun the same command to pick up where it left off.

---

## Requirements

- Python 3.11+
- API keys: Anthropic (required for both pipelines), OpenRouter (required for eval harness response generation, optional for prompt creation difficulty calibration)
- Core dependencies: `anthropic`, `openai`, `numpy`, `scikit-learn`, `scipy`, `pydantic`, `openpyxl`

## License

TBD

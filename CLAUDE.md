# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LLM-as-a-Judge evaluation framework for ECG interpretation models using DeepSeek via Fireworks API. This is a deterministic-first, LLM-second evaluation system with strict verdict schemas.

## Development Setup

### Install Dependencies
```bash
pip install -r requirements.txt
# Or install individually:
pip install pandas pyarrow requests python-dotenv
# Optional for schema validation:
pip install jsonschema
```

### Environment Configuration
```bash
cp env.example .env
# Add your Fireworks API key to .env:
# FIREWORKS_API_KEY=your_api_key_here
```

## Common Commands

### Run Evaluation
```bash
# Basic evaluation
python judge_eval.py \
  --json /path/to/generations.json \
  --parquet /path/to/metadata.parquet \
  --output /path/to/results.json

# Sample with stratification
python judge_eval.py \
  --json generations.json \
  --parquet metadata.parquet \
  --output results.json \
  --sample 200 \
  --stratify \
  --seed 42

# Evaluate specific categories
python judge_eval.py \
  --json generations.json \
  --parquet metadata.parquet \
  --output results.json \
  --categories json_interpretation interpretation_complex \
  --csv results.csv
```

### Debug Mode
```bash
export LLM_JUDGE_DEBUG=1
python judge_eval.py --verbose ...
```

## Architecture

### Core Components

1. **`llm_client.py`**: Fireworks DeepSeek API client
   - Handles JSON-focused chat completions
   - Retry logic and error handling
   - Session management for API calls

2. **`judges.py`**: Judge implementations and registry
   - `Judge` protocol for all judge types
   - `JudgeRegistry` for judge registration
   - `Verdict` dataclass for standardized outputs
   - Deterministic judges for numeric/exact matching
   - LLM-assisted judges for semantic evaluation

3. **`merge_utils.py`**: Data merging and sampling utilities
   - Loads and normalizes generation JSON
   - Merges with parquet metadata
   - Handles sampling and stratification
   - Maps categories to appropriate judges

4. **`judge_eval.py`**: CLI interface for batch evaluation
   - Argument parsing and validation
   - Orchestrates evaluation pipeline
   - Aggregates results and generates reports
   - Continuous metrics (MAE, Pearson, Spearman, ICC)
   - Subcategory accuracy for categorical predictions
   - Checkpointing for long-running evaluations

### Judge Categories

- **Deterministic**: `json_interpretation`, `ecg_interval`, `lvef`, `classification`, `acs_severity`, `culprit_artery`, `afib_risk`, `urgency_assessment`
- **LLM-Assisted**: `interpretation_complex`, category-specific judges, localization judges

### Data Flow

1. Load generation JSON and parquet metadata
2. Merge on `.npy` basename matching `Waveform_psapath`
3. Sample records (optional stratification)
4. Apply appropriate judges based on `prompt_category`
5. Aggregate scores with weighted averaging
6. Output detailed and summary results

## Key Implementation Details

### Verdict Schema
Every judge returns a standardized `Verdict` with:
- `category`: Judge category name
- `score`: 0.0-1.0 performance score
- `schema_valid`: Boolean for schema validation
- `field_scores`: Per-field scores dictionary
- `diffs`: Field differences with predictions/ground truth
- `hallucinations`: List of unsupported claims
- `rationale`: Explanation string

### Tolerance Values
- Heart Rate (HR): ±5 bpm
- PR Interval: ±20 ms
- QT/QTc Intervals: ±20 ms
- LVEF: ±5%

### Category Weights
Aggregation uses weighted averaging with configurable weights in `CATEGORY_WEIGHTS` dictionary.

## Adding New Judges

1. Implement the `Judge` protocol in `judges.py`
2. Register with `registry.register(name, judge_instance)`
3. Update category mapping in `merge_utils.py:get_category_judge_mapping()`
4. Add category weight to `CATEGORY_WEIGHTS` if needed

## Output Files

- `judge_analysis.json`: Detailed per-example verdicts
- `judge_analysis_summary.json`: Category-level statistics
- `judge_analysis_results.csv`: Flat format for analysis (optional)

## HeartWise lab rules and skills

Read and follow AGENTS.md (managed HeartWise rules and Notion skills, including `heartwise-dataset-update`):

@AGENTS.md

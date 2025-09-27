# LLM-as-a-Judge Module

A deterministic-first, LLM-second evaluation framework for ECG interpretation tasks using DeepSeek via Fireworks API.

## Overview

This module provides comprehensive evaluation capabilities for ECG interpretation models with:
- **Deterministic-first evaluation**: Numeric tolerances, schema validation, exact matching
- **LLM-assisted evaluation**: Semantic understanding for complex interpretation tasks
- **Strict verdict schema**: Standardized scoring with detailed field-level analysis
- **Offline evaluator**: CLI tool for batch evaluation with sampling and stratification

## Architecture

### Core Components

1. **`llm_client.py`**: Fireworks DeepSeek client with JSON-focused chat interface
2. **`judges.py`**: Core evaluation judges and utilities with strict verdict schema
3. **`merge_utils.py`**: Utilities for merging generation JSON with parquet metadata
4. **`judge_eval.py`**: Offline evaluator CLI for batch processing
5. **`ontology/ecg_ontology.json`**: Canonical ECG terminology with synonyms
6. **`schemas/json_interpretation.schema.json`**: Strict JSON schema for validation

### Evaluation Philosophy

- **Deterministic fields are final**: LLM cannot override numeric measurements or exact matches
- **Tolerance-based scoring**: HR ±5 bpm, PR/QT/QTc ±20 ms, LVEF ±5%
- **Schema validation**: JSON structure validation with jsonschema (optional)
- **Semantic evaluation**: LLM-assisted finding extraction with F1 scoring
- **Hallucination detection**: Penalty for unsupported critical claims

## Installation

### Dependencies

```bash
pip install pandas pyarrow requests python-dotenv
# Optional: pip install jsonschema
```

### Environment Setup

1. Copy the environment template:
   ```bash
   cp env.example .env
   ```

2. Add your Fireworks API key to `.env`:
   ```
   FIREWORKS_API_KEY=fw_3Zf7G6Ks1hqkkbqAMKndAKeW
   ```

## Usage

### Basic CLI Evaluation

```bash
python judge_eval.py \
  --json /path/to/generations.json \
  --parquet /path/to/metadata.parquet \
  --output /path/to/results.json
```

### Advanced Options

```bash
python judge_eval.py \
  --json /volume/ECG_Tokenizer/checkpoints/.../val_generations_epoch_3.json \
  --parquet /volume/ECG_tokenizer/output/combined_test_qa_m5k_h5k.parquet \
  --output /volume/LLM_JUDGE/judge_analysis.json \
  --categories json_interpretation interpretation_complex \
  --sample 200 \
  --seed 42 \
  --stratify \
  --csv /volume/LLM_JUDGE/results.csv
```

### Parameters

- `--json`: Path to generations JSON file (required)
- `--parquet`: Path to parquet metadata file (required)
- `--output`: Path to output JSON file (required)
- `--categories`: Specific categories to evaluate (optional)
- `--sample`: Number of examples to sample (optional)
- `--seed`: Random seed for reproducibility (default: 42)
- `--stratify`: Stratify sampling by prompt_category (optional)
- `--csv`: Path to output CSV file (optional)

## Judge Categories

### Deterministic Judges

- **`json_interpretation_judge`**: Schema validation, field-by-field comparison
- **`ecg_interval_judge`**: HR/PR/QT/QTc with tolerance-based scoring
- **`lvef_judge`**: LVEF with ±5% tolerance and functional band bonus
- **`classification_judge`**: Exact string matching for categorical tasks
- **`acs_severity_judge`**: ACS severity classification
- **`culprit_artery_judge`**: Culprit artery identification
- **`afib_risk_judge`**: AFib risk assessment
- **`urgency_assessment_judge`**: Clinical urgency evaluation

### LLM-Assisted Judges

- **`interpretation_judge`**: Semantic finding extraction with F1 scoring
- **Category judges**: `category_rhythm`, `category_infarct_ischemia`, etc.
- **Localization judges**: `localization_st_elevation`, `localization_st_depression`, etc.

## Verdict Schema

Each evaluation produces a standardized verdict:

```json
{
  "category": "string",
  "score": 0.0-1.0,
  "schema_valid": true/false,
  "field_scores": {"field": 0.0-1.0},
  "diffs": {"field": {"pred": value, "gt": value, "abs_err": error}},
  "hallucinations": ["unsupported_claim"],
  "rationale": "explanation"
}
```

## Output Files

### Detailed Results (`judge_analysis.json`)
- Per-example verdicts with field-level scores
- Aggregated results by category
- Comprehensive evaluation metrics

### Summary Results (`judge_summary_by_category.json`)
- Category-level statistics
- Mean scores and counts
- Judge-specific performance

### CSV Export (optional)
- Flat format for quick analysis
- Per-example scores with judge breakdowns

## Category Weights

The framework uses weighted aggregation across categories:

```python
CATEGORY_WEIGHTS = {
    "json_interpretation": 0.15,
    "interpretation_complex": 0.20,
    "ecg_interval": 0.15,
    "lvef": 0.10,
    "classification": 0.10,
    "acs_severity": 0.10,
    "culprit_artery": 0.05,
    "afib_risk": 0.05,
    "urgency_assessment": 0.05,
    # ... localization and category judges: 0.05 each
}
```

## Data Requirements

### Generations JSON Format
```json
{
  "filename1.npy": {
    "Generation": "model_output",
    "Ground truth": "reference_answer",
    "Prompt": "input_prompt"
  }
}
```

### Parquet Metadata Format
Required columns:
- `Waveform_psapath`: Path to waveform file
- `prompt_category`: Category for judge selection

## Reliability Features

- **Self-consistency**: Optional 3-call evaluation with temperature jitter
- **Versioned ontology**: Critical labels list for penalty calculation
- **Deterministic fallback**: LLM failures don't break evaluation
- **Comprehensive logging**: Detailed error reporting and warnings

## Security

- API keys loaded from environment variables
- `.env` files excluded from version control
- No hardcoded secrets in source code

## Troubleshooting

### Common Issues

1. **Missing API key**: Ensure `FIREWORKS_API_KEY` is set in `.env`
2. **Import errors**: Install required dependencies with pip
3. **Merge failures**: Check that parquet has required columns
4. **LLM failures**: Framework continues with deterministic judges only

### Debug Mode

Set environment variable for verbose logging:
```bash
export LLM_JUDGE_DEBUG=1
python judge_eval.py ...
```

## Contributing

When adding new judges:
1. Implement the `Judge` protocol
2. Register with `judge_registry`
3. Update category mapping in `merge_utils.py`
4. Add tests and documentation

## License

This module is part of the ECG Tokenizer project.
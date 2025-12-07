# LLM-as-a-Judge Module

A deterministic-first, LLM-second evaluation framework for ECG interpretation tasks using DeepSeek via Fireworks API.

## Overview

This module provides comprehensive evaluation capabilities for ECG interpretation models with:
- **Deterministic-first evaluation**: Numeric tolerances, schema validation, exact matching
- **LLM-assisted evaluation**: Semantic understanding for complex interpretation tasks
- **Comprehensive continuous metrics**: MAE, Pearson correlation, Spearman, ICC for numeric predictions
- **Strict verdict schema**: Standardized scoring with detailed field-level analysis
- **Batch comparison tools**: Automated multi-model evaluation and comparison

## Quick Start

### Single Model Evaluation
```bash
python judge_eval.py \
  --json data/model_generations.json \
  --parquet /path/to/metadata.parquet \
  --output output/results.json \
  --verbose
```

### Multi-Model Comparison
```bash
python run_comparison.py \
  --parquet /volume/ECG_tokenizer/output/combined_test_qa_m5k_h5k.parquet \
  --verbose
```

See [`COMPARISON_README.md`](COMPARISON_README.md) for detailed comparison workflow documentation.

## Architecture

### Core Components

1. **`llm_client.py`**: Fireworks DeepSeek client with JSON-focused chat interface
2. **`judges.py`**: Core evaluation judges and utilities with strict verdict schema
3. **`merge_utils.py`**: Utilities for merging generation JSON with parquet metadata
4. **`judge_eval.py`**: CLI evaluator with continuous metrics, subcategory accuracy, and checkpointing
5. **`run_comparison.py`**: Meta script for batch evaluation and model comparison
6. **`ontology/ecg_ontology.json`**: Canonical ECG terminology with synonyms
7. **`schemas/json_interpretation.schema.json`**: Strict JSON schema for validation

### Evaluation Philosophy

- **Deterministic fields are final**: LLM cannot override numeric measurements or exact matches
- **Tolerance-based scoring**: HR ±5 bpm, PR/QT/QTc ±20 ms, LVEF ±5%
- **Schema validation**: JSON structure validation with jsonschema (optional)
- **Semantic evaluation**: LLM-assisted finding extraction with F1 scoring
- **Hallucination detection**: Penalty for unsupported critical claims
- **Continuous metrics**: MAE, Pearson correlation, Spearman, ICC for regression tasks

## Installation

### Dependencies

```bash
pip install -r requirements.txt
```

Required packages:
- pandas >= 1.5.0
- pyarrow >= 10.0.0
- requests >= 2.28.0
- python-dotenv >= 0.19.0
- jsonschema >= 4.0.0 (optional)

### Environment Setup

1. Copy the environment template:
   ```bash
   cp env.example .env
   ```

2. Add your Fireworks API key to `.env`:
   ```
   FIREWORKS_API_KEY=your_api_key_here
   ```

## Usage

### Enhanced Single Model Evaluation

Evaluate a single model with comprehensive metrics including continuous statistics:

```bash
python judge_eval.py \
  --json /path/to/generations.json \
  --parquet /path/to/metadata.parquet \
  --output results.json \
  --sample 1000 \
  --stratify \
  --verbose \
  --checkpoint-interval 500 \
  --generation-key generated_answer
```

**Output files:**
- `results.json` - Full results with per-example verdicts
- `results_summary.json` - Aggregated statistics with continuous metrics
- `results_enhanced.csv` - Per-example details in CSV format

**Continuous metrics computed:**
- **MAE** (Mean Absolute Error): Average prediction error
- **Pearson Correlation**: Linear correlation coefficient
- **Spearman Correlation**: Rank-order correlation
- **ICC** (Intraclass Correlation): Agreement/reliability metric

### Multi-Model Batch Comparison

Automatically evaluate and compare multiple models:

```bash
python run_comparison.py \
  --data-dir data \
  --parquet /path/to/metadata.parquet \
  --output-dir output/comparison \
  --sample 1000 \
  --verbose
```

**What it does:**
1. Discovers all JSON files in `data/` directory
2. Runs evaluation on each model
3. Generates pairwise comparisons
4. Creates comparison reports (JSON + CSV)

**Output files:**
- `{model}_evaluation.json` - Per-model evaluation results
- `{model}_evaluation_summary.json` - Per-model statistics
- `{model}_evaluation_enhanced.csv` - Per-model CSV
- `comparison_{model1}_vs_{model2}_TIMESTAMP.json` - Detailed comparison
- `comparison_{model1}_vs_{model2}_TIMESTAMP.csv` - Tabular comparison

See [`COMPARISON_README.md`](COMPARISON_README.md) for complete documentation.

### Command Line Parameters

**Common options:**
- `--json`: Path to generations JSON file
- `--parquet`: Path to parquet metadata file
- `--output`: Path to output JSON file
- `--output-dir`: Directory for outputs (comparison script)
- `--sample`: Number of examples to sample
- `--seed`: Random seed for reproducibility (default: 42)
- `--stratify`: Stratify sampling by prompt_category
- `--verbose`: Enable verbose output
- `--categories`: Specific categories to evaluate
- `--checkpoint-interval`: Save partial results every N examples (for long runs)
- `--generation-key`: JSON key for model output (e.g., `generated_answer`, `raw_decoded`)

**Comparison-specific options:**
- `--data-dir`: Directory with JSON files (default: `data`)
- `--skip-eval`: Skip evaluation, only compare existing results

## Judge Categories

### Deterministic Judges

- **`json_interpretation_judge`**: Schema validation, field-by-field comparison
  - Computes continuous metrics for numeric fields (HR, PR, QT, QTc)
- **`ecg_interval_judge`**: HR/PR/QT/QTc with tolerance-based scoring
  - Reports MAE, Pearson, Spearman, ICC per interval
- **`lvef_judge`**: LVEF with ±5% tolerance and functional band scoring
  - Continuous metrics for ejection fraction predictions
- **`classification_judge`**: Exact string matching for categorical tasks
- **`acs_severity_judge`**: ACS severity classification with subcategory accuracy breakdown
- **`culprit_artery_judge`**: Culprit artery identification
- **`afib_risk_judge`**: AFib risk assessment
- **`urgency_assessment_judge`**: Clinical urgency evaluation

### LLM-Assisted Judges

- **`interpretation_judge`**: Semantic finding extraction with F1 scoring
- **Category judges**: `category_rhythm`, `category_infarct_ischemia`, etc.
- **Localization judges**: `localization_st_elevation`, `localization_st_depression`, etc.

## Continuous Metrics

For numeric predictions (heart rate, intervals, LVEF), the framework computes:

### MAE (Mean Absolute Error)
```
MAE = mean(|prediction - ground_truth|)
```
Lower is better. Shows average prediction error in original units.

### Pearson Correlation
```
r = cov(pred, gt) / (std(pred) * std(gt))
```
Range: [-1, 1]. Measures linear correlation strength.

### Spearman Correlation
```
ρ = Pearson(rank(pred), rank(gt))
```
Range: [-1, 1]. Measures monotonic relationship, robust to outliers.

### ICC (Intraclass Correlation Coefficient)
```
ICC[2,1] = (MSsubject - MSresidual) / (MSsubject + (k-1)*MSresidual + k*(MSrater - MSresidual)/n)
```
Range: [-1, 1]. Assesses agreement/reliability between raters.

### Example Output
```
ecg_interval          | Count:   70 | Mean: 0.1167 | Std: 0.3103
  heart_rate          → MAE 5.234 ± 2.156 | Pearson 0.923 | Spearman 0.915 | ICC 0.911
  pr_interval         → MAE 18.45 ± 12.3 | Pearson 0.856 | Spearman 0.842 | ICC 0.831

lvef                  | Count:  250 | Mean: 0.7918 | Std: 0.2833
  lvef                → MAE 4.21 ± 3.45 | Pearson 0.945 | Spearman 0.938 | ICC 0.941
```

## Verdict Schema

Each evaluation produces a standardized verdict:

```json
{
  "category": "string",
  "score": 0.0-1.0,
  "schema_valid": true/false,
  "field_scores": {"field": 0.0-1.0},
  "diffs": {
    "field": {
      "pred": value,
      "gt": value,
      "abs_err": error,
      "tolerance": tolerance,
      "within_tolerance": true/false
    }
  },
  "hallucinations": ["unsupported_claim"],
  "rationale": "explanation"
}
```

## Comparison Output Schema

Comparison reports include:

```json
{
  "evaluation_1": {
    "name": "Model1_E3",
    "overall_score": 0.5256,
    "total_examples": 10000
  },
  "evaluation_2": {
    "name": "Model2_E4",
    "overall_score": 0.5381,
    "total_examples": 10000
  },
  "overall_comparison": {
    "absolute_change": 0.0125,
    "relative_change_percent": 2.39,
    "direction": "IMPROVED",
    "winner": "Model2_E4"
  },
  "category_comparisons": {
    "category_name": {
      "evaluation_1": {"mean_score": 0.45, "std_score": 0.32, "count": 100},
      "evaluation_2": {"mean_score": 0.52, "std_score": 0.30, "count": 100},
      "absolute_change": 0.07,
      "relative_change_percent": 15.56,
      "direction": "IMPROVED",
      "continuous_metrics": {
        "heart_rate": {
          "evaluation_1": {"mae": 5.2, "pearson": 0.91, "icc": 0.89},
          "evaluation_2": {"mae": 4.8, "pearson": 0.93, "icc": 0.92}
        }
      }
    }
  }
}
```

## Category Weights

The framework uses weighted aggregation across categories:

```python
CATEGORY_WEIGHTS = {
    "json_interpretation": 0.25,
    "interpretation": 0.20,
    "ecg_interval": 0.15,
    "lvef": 0.10,
    "classification": 0.10,
    "acs_severity": 0.05,
    "culprit_artery": 0.05,
    "afib_risk": 0.05,
    "urgency_assessment": 0.05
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
- `Waveform_psapath`: Path to waveform file (for matching with JSON keys)
- `prompt_category`: Category for judge selection

## Reliability Features

- **Self-consistency**: Optional 3-call evaluation with temperature jitter
- **Versioned ontology**: Critical labels list for penalty calculation
- **Deterministic fallback**: LLM failures don't break evaluation
- **Comprehensive logging**: Detailed error reporting and warnings
- **Reproducible sampling**: Seeded random sampling for consistency
- **Continuous metrics**: Robust statistical measures (Pearson, ICC, MAE)

## Security

- API keys loaded from environment variables via `.env` file
- `.env` files excluded from version control
- No hardcoded secrets in source code
- Safe JSON parsing with error handling

## Troubleshooting

### Common Issues

1. **Missing API key**
   ```
   Error: FIREWORKS_API_KEY not found in environment variables
   ```
   **Solution**: Ensure `.env` file exists with valid API key, run from `/volume/LLM_JUDGE` directory

2. **Import errors**
   ```
   ModuleNotFoundError: No module named 'pandas'
   ```
   **Solution**: Install dependencies with `pip install -r requirements.txt`

3. **Merge failures**
   ```
   Warning: No waveform path column found
   ```
   **Solution**: Check that parquet has required columns (`Waveform_psapath`, `prompt_category`)

4. **LLM evaluation failures**
   - Framework continues with deterministic judges only
   - Check API key validity and network connectivity
   - Review logs for specific error messages

5. **No JSON files found**
   ```
   No JSON files found in data
   ```
   **Solution**: Verify JSON files exist in specified `--data-dir` directory

### Debug Mode

Set environment variable for verbose logging:
```bash
export LLM_JUDGE_DEBUG=1
python judge_eval.py --verbose ...
```

## Workflows

### Workflow 1: Single Model Evaluation
```bash
# Evaluate one model with full metrics
python judge_eval.py \
  --json data/model_epoch_5.json \
  --parquet /path/to/metadata.parquet \
  --output output/model_e5_results.json \
  --verbose \
  --checkpoint-interval 500
```

### Workflow 2: Multi-Model Comparison
```bash
# Place all model JSONs in data/ folder
ls data/
# model1_epoch_3.json
# model2_epoch_4.json

# Run automated comparison
python run_comparison.py \
  --parquet /path/to/metadata.parquet \
  --output-dir output/comparison_20250930

# Review comparison results
cat output/comparison_20250930/comparison_*.csv
```

### Workflow 3: Sampled Testing
```bash
# Quick test with 100 samples
python run_comparison.py \
  --parquet /path/to/metadata.parquet \
  --sample 100 \
  --output-dir output/quick_test
```

### Workflow 4: Category-Specific Analysis
```bash
# Evaluate only specific categories
python judge_eval.py \
  --json data/model.json \
  --parquet /path/to/metadata.parquet \
  --output output/interval_analysis.json \
  --categories ecg_interval lvef
```

## Contributing

When adding new judges:
1. Implement the `Judge` protocol in `judges.py`
2. Register with `registry.register(name, judge_instance)`
3. Update category mapping in `merge_utils.py:get_category_judge_mapping()`
4. Add category weight to `CATEGORY_WEIGHTS` if needed
5. Add tests and documentation

When adding new metrics:
1. Implement metric function in `judge_eval.py`
2. Update `_compute_continuous_metrics()` to include new metric
3. Update `print_summary()` to display new metric
4. Update comparison logic in `run_comparison.py`
5. Document metric in this README

## Files and Directories

```
LLM_JUDGE/
├── README.md                      # This file
├── COMPARISON_README.md           # Detailed comparison workflow docs
├── CLAUDE.md                      # Project instructions for Claude Code
├── requirements.txt               # Python dependencies
├── .env                          # API keys (not in git)
├── env.example                   # Template for .env
│
├── judge_eval.py                 # CLI with continuous metrics and checkpointing
├── run_comparison.py             # Multi-model comparison script
├── run_comparison.sh             # Wrapper script
├── judges.py                     # Judge implementations
├── llm_client.py                 # Fireworks API client
├── merge_utils.py                # Data merging utilities
│
├── data/                         # Input JSON files
│   ├── Model1_epoch_3.json
│   └── Model2_epoch_4.json
│
├── output/                       # Evaluation results
│   ├── *_evaluation.json
│   ├── *_evaluation_summary.json
│   ├── *_evaluation_enhanced.csv
│   └── comparison_*.{json,csv}
│
├── ontology/                     # ECG terminology
│   └── ecg_ontology.json
│
└── schemas/                      # JSON schemas
    └── json_interpretation.schema.json
```

## Performance

- **Deterministic judges**: ~1000 examples/second
- **LLM-assisted judges**: ~10-50 examples/second (depends on API latency)
- **Recommended sampling**: 500-1000 examples for quick tests, 5000+ for production

## Citation

If you use this evaluation framework in your research, please cite:

```bibtex
@software{llm_judge_ecg,
  title = {LLM-as-a-Judge: ECG Interpretation Evaluation Framework},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/your-repo/LLM_JUDGE}
}
```

## License

This module is part of the ECG Tokenizer project.

## Support

For issues and questions:
- Check [`COMPARISON_README.md`](COMPARISON_README.md) for comparison workflow details
- Review Troubleshooting section above
- Check logs with `--verbose` flag
- Verify `.env` file is properly configured

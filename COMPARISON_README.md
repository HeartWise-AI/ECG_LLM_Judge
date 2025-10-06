# LLM-as-a-Judge Model Comparison Script

Automated script for evaluating multiple model generations and comparing their performance with comprehensive metrics including MAE, Pearson correlation, and ICC.

## Quick Start

### 1. Navigate to LLM_JUDGE directory
```bash
cd /volume/LLM_JUDGE
```

### 2. Run comparison on all JSON files in data/ folder
```bash
python3 run_comparison.py \
  --parquet /volume/ECG_tokenizer/output/combined_test_qa_m5k_h5k.parquet \
  --verbose
```

Or use the wrapper script:
```bash
./run_comparison.sh \
  --parquet /volume/ECG_tokenizer/output/combined_test_qa_m5k_h5k.parquet \
  --verbose
```

### 3. With sampling (faster, recommended for testing)
```bash
python3 run_comparison.py \
  --parquet /volume/ECG_tokenizer/output/combined_test_qa_m5k_h5k.parquet \
  --sample 1000 \
  --output-dir output/comparison_results
```

## Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--data-dir` | Directory containing JSON generation files | `data` |
| `--parquet` | Path to parquet metadata file | **Required** |
| `--output-dir` | Directory for evaluation outputs | `output` |
| `--sample` | Sample size for evaluation (None = all data) | None |
| `--skip-eval` | Skip evaluation, only compare existing results | False |
| `--verbose` | Enable verbose output | False |

## What It Does

The script performs three main tasks:

### 1. Discovery
Automatically discovers all JSON generation files in the `data/` directory.

**Currently found:**
- `Llama3.2_prefix_tuning_val_generations_epoch_3.json`
- `MedGemma_prefix_tuning_val_generations_epoch_4.json`

### 2. Evaluation
For each JSON file, runs `judge_eval_enhanced.py` with:

**Metrics computed:**
- **Categorical scores**: 0-1 score per category
- **Continuous metrics** (for numeric fields like HR, intervals, LVEF):
  - MAE (Mean Absolute Error)
  - MAE Standard Deviation
  - **Pearson Correlation** ⭐
  - Spearman Correlation
  - ICC (Intraclass Correlation Coefficient)

**Output files per model:**
- `{model}_evaluation.json` - Full results with per-example verdicts
- `{model}_evaluation_summary.json` - Aggregated statistics
- `{model}_evaluation_enhanced.csv` - Per-example details in CSV format

### 3. Comparison
Generates pairwise comparisons between all evaluated models:

**Comparison includes:**
- Overall score changes (absolute and relative)
- Per-category performance comparison
- Continuous metrics comparison (MAE, Pearson, ICC changes)
- Winner determination

**Output files:**
- `comparison_{model1}_vs_{model2}_TIMESTAMP.json` - Full comparison
- `comparison_{model1}_vs_{model2}_TIMESTAMP.csv` - Tabular format

## Output Structure

```
output/
├── Llama3.2_prefix_tuning_val_generations_epoch_3_evaluation.json
├── Llama3.2_prefix_tuning_val_generations_epoch_3_evaluation_summary.json
├── Llama3.2_prefix_tuning_val_generations_epoch_3_evaluation_enhanced.csv
├── MedGemma_prefix_tuning_val_generations_epoch_4_evaluation.json
├── MedGemma_prefix_tuning_val_generations_epoch_4_evaluation_summary.json
├── MedGemma_prefix_tuning_val_generations_epoch_4_evaluation_enhanced.csv
├── comparison_Llama3.2_E3_vs_MedGemma_E4_20250930_123456.json
└── comparison_Llama3.2_E3_vs_MedGemma_E4_20250930_123456.csv
```

## Example Output

### Console Summary
```
================================================================================
COMPARISON SUMMARY
================================================================================

Evaluation 1: Llama3.2_E3
  Overall Score: 0.5256
  Total Examples: 10000

Evaluation 2: MedGemma_E4
  Overall Score: 0.5381
  Total Examples: 10000

Overall Comparison:
  Absolute Change: +0.0125
  Relative Change: +2.39%
  Direction: IMPROVED
  Winner: MedGemma_E4

Top 5 Improved Categories:
--------------------------------------------------------------------------------
  category_pericarditis          +0.2000 (+31.57%)
  urgency_assessment             +0.0962 (+38.48%)
  structural_heart_disease       +0.0600 (+11.77%)
  category_conduction            +0.0587 (+13.09%)
  category_infarct_ischemia      +0.0461 (+9.88%)
```

### CSV Output
The CSV contains detailed per-category comparisons including:
- Sample counts
- Mean and std scores for both models
- Absolute and relative changes
- Direction (IMPROVED/DECLINED)
- Continuous metrics (MAE, Pearson, ICC) for both models

## Troubleshooting

### Error: "FIREWORKS_API_KEY not found"
**Solution:** Ensure you're running from `/volume/LLM_JUDGE` directory where `.env` file exists.

```bash
cd /volume/LLM_JUDGE
python3 run_comparison.py ...
```

### Error: "No JSON files found"
**Solution:** Check that JSON files exist in `data/` directory:
```bash
ls -lh data/*.json
```

### Error: "Parquet file not found"
**Solution:** Verify parquet path exists:
```bash
ls -lh /volume/ECG_tokenizer/output/*.parquet
```

## Advanced Usage

### Compare only existing results (skip evaluation)
If you've already run evaluations and just want to regenerate comparisons:

```bash
python3 run_comparison.py \
  --skip-eval \
  --output-dir output
```

### Custom data directory
```bash
python3 run_comparison.py \
  --data-dir /path/to/custom/data \
  --parquet /path/to/metadata.parquet
```

### Large datasets with sampling
For faster testing on large datasets:
```bash
python3 run_comparison.py \
  --parquet /volume/ECG_tokenizer/output/combined_test_qa_m5k_h5k.parquet \
  --sample 500 \
  --output-dir output/sample_test
```

## Dependencies

Required packages (from `requirements.txt`):
- pandas >= 1.5.0
- pyarrow >= 10.0.0
- requests >= 2.28.0
- python-dotenv >= 0.19.0
- jsonschema >= 4.0.0 (optional)

## See Also

- `CLAUDE.md` - Main project documentation
- `judge_eval_enhanced.py` - Core evaluation script
- `judges.py` - Judge implementations
- `merge_utils.py` - Data merging utilities

#!/usr/bin/env python3
"""
Enhanced offline evaluator CLI with comprehensive CSV output.
Includes prompt, ground truth, generation, and all judge outputs in CSV.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional, Callable
import pandas as pd
import numpy as np

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from merge_utils import (
    load_generations_json,
    load_parquet_metadata,
    merge_generations_with_metadata,
    sample_records,
    get_category_judge_mapping
)
from judges import registry, aggregate_scores


_NUMERIC_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")


def _to_float(value: Any) -> Optional[float]:
    """Best-effort conversion of arbitrary values to float."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        try:
            return float(stripped)
        except ValueError:
            match = _NUMERIC_PATTERN.search(stripped.replace(",", ""))
            if match:
                try:
                    return float(match.group())
                except ValueError:
                    return None
    return None


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Assign ranks to values using average ranks for ties."""
    if values.size == 0:
        return values.astype(float)

    sorter = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    i = 0
    eps = 1e-12
    while i < values.size:
        j = i
        while j + 1 < values.size and abs(values[sorter[j]] - values[sorter[j + 1]]) <= eps:
            j += 1
        rank = (i + j + 2) / 2.0  # 1-based ranks averaged across ties
        ranks[sorter[i:j + 1]] = rank
        i = j + 1
    return ranks


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Compute Pearson correlation, guarding against constant vectors."""
    if x.size < 2:
        return None
    x_mean = x.mean()
    y_mean = y.mean()
    x_dev = x - x_mean
    y_dev = y - y_mean
    denom = np.sqrt((x_dev ** 2).mean() * (y_dev ** 2).mean())
    if denom == 0:
        return None
    return float((x_dev * y_dev).mean() / denom)


def _spearman_corr(preds: np.ndarray, gts: np.ndarray) -> Optional[float]:
    """Compute Spearman rank correlation without SciPy dependency."""
    if preds.size < 2 or gts.size < 2:
        return None
    ranked_preds = _rankdata(preds)
    ranked_gts = _rankdata(gts)
    return _pearson_corr(ranked_preds, ranked_gts)


def _icc_2_1(preds: np.ndarray, gts: np.ndarray) -> Optional[float]:
    """Compute two-way random-effects single-measure ICC (ICC[2,1])."""
    if preds.size < 2 or gts.size < 2:
        return None

    data = np.column_stack((preds, gts))
    n, k = data.shape
    if n < 2 or k != 2:
        return None

    mean_subject = data.mean(axis=1, keepdims=True)
    mean_rater = data.mean(axis=0, keepdims=True)
    grand_mean = data.mean()

    ss_subject = k * np.sum((mean_subject - grand_mean) ** 2)
    ss_rater = n * np.sum((mean_rater - grand_mean) ** 2)
    ss_residual = np.sum((data - mean_subject - mean_rater + grand_mean) ** 2)

    df_subject = n - 1
    df_rater = k - 1
    df_residual = df_subject * df_rater if df_subject > 0 and df_rater > 0 else 0

    ms_subject = ss_subject / df_subject if df_subject > 0 else 0.0
    ms_rater = ss_rater / df_rater if df_rater > 0 else 0.0
    ms_residual = ss_residual / df_residual if df_residual > 0 else 0.0

    denominator = ms_subject + (k - 1) * ms_residual + (k * (ms_rater - ms_residual) / n)
    if denominator == 0:
        return None
    return float((ms_subject - ms_residual) / denominator)


def _compute_continuous_metrics(preds: List[float], gts: List[float]) -> Optional[Dict[str, Any]]:
    """Compute summary statistics for continuous predictions."""
    if not preds or not gts or len(preds) != len(gts):
        return None

    preds_arr = np.asarray(preds, dtype=float)
    gts_arr = np.asarray(gts, dtype=float)
    errors = np.abs(preds_arr - gts_arr)

    metrics: Dict[str, Any] = {
        "count": int(preds_arr.size),
        "mae": float(errors.mean()),
        "mae_std": float(errors.std(ddof=0))
    }

    pearson = _pearson_corr(preds_arr, gts_arr)
    metrics["pearson"] = pearson if pearson is None else float(pearson)

    spearman = _spearman_corr(preds_arr, gts_arr)
    metrics["spearman"] = spearman if spearman is None else float(spearman)

    icc = _icc_2_1(preds_arr, gts_arr)
    metrics["icc"] = icc if icc is None else float(icc)

    return metrics

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Enhanced evaluator with comprehensive CSV output",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic evaluation with enhanced CSV
  python judge_eval_enhanced.py \\
    --json /path/to/generations.json \\
    --parquet /path/to/metadata.parquet \\
    --output /path/to/results.json

  # Sample 50 records
  python judge_eval_enhanced.py \\
    --json /path/to/generations.json \\
    --parquet /path/to/metadata.parquet \\
    --output /path/to/results.json \\
    --sample 50 \\
    --seed 42
        """
    )

    parser.add_argument(
        "--json",
        required=True,
        help="Path to generations JSON file"
    )
    parser.add_argument(
        "--parquet",
        required=True,
        help="Path to parquet metadata file"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to output JSON file"
    )
    parser.add_argument(
        "--categories",
        nargs="*",
        help="Specific categories to evaluate (default: all)"
    )
    parser.add_argument(
        "--sample",
        type=int,
        help="Randomly sample N merged examples"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--stratify",
        action="store_true",
        help="Stratify sampling by prompt_category"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        help="Save partial outputs after every N processed examples (default: disabled)"
    )

    return parser.parse_args()

def load_and_merge_data(json_path: str, parquet_path: str, verbose: bool = False) -> List[Dict[str, Any]]:
    """Load and merge generation JSON with parquet metadata."""
    if verbose:
        print(f"Loading generations from: {json_path}")

    # Load generations JSON
    generations = load_generations_json(json_path)
    if verbose:
        print(f"Loaded {len(generations)} generations")

    # Load parquet metadata
    if verbose:
        print(f"Loading metadata from: {parquet_path}")

    metadata_df = load_parquet_metadata(parquet_path)
    if verbose:
        print(f"Loaded {len(metadata_df)} metadata records")
        print(f"Columns: {list(metadata_df.columns)}")

    # Merge data
    if verbose:
        print("Merging generations with metadata...")

    merged_records = merge_generations_with_metadata(generations, metadata_df)

    # Count matches
    matched_count = sum(1 for r in merged_records if r['matched'])
    if verbose:
        print(f"Successfully matched {matched_count}/{len(merged_records)} records")

    return merged_records

def sample_data(records: List[Dict[str, Any]], args, verbose: bool = False) -> List[Dict[str, Any]]:
    """Sample records if requested."""
    if args.sample is None:
        return records

    if verbose:
        print(f"Sampling {args.sample} records...")
        if args.stratify:
            print("Using stratified sampling by prompt_category")

    sampled_records = sample_records(
        records,
        sample_size=args.sample,
        stratify_by="prompt_category" if args.stratify else None,
        seed=args.seed
    )

    if verbose:
        print(f"Sampled {len(sampled_records)} records")

    return sampled_records

def filter_by_categories(records: List[Dict[str, Any]], categories: Optional[List[str]], verbose: bool = False) -> List[Dict[str, Any]]:
    """Filter records by categories if specified."""
    if not categories:
        return records

    if verbose:
        print(f"Filtering by categories: {categories}")

    filtered_records = []
    for record in records:
        prompt_category = record.get('prompt_category', 'unknown')
        if prompt_category in categories:
            filtered_records.append(record)

    if verbose:
        print(f"Filtered to {len(filtered_records)} records")

    return filtered_records

def evaluate_records(
    records: List[Dict[str, Any]],
    verbose: bool = False,
    checkpoint_interval: Optional[int] = None,
    checkpoint_callback: Optional[Callable[[Dict[str, Any], int], None]] = None
) -> Dict[str, Any]:
    """Evaluate all records using appropriate judges, with optional checkpointing."""
    category_judge_map = get_category_judge_mapping()

    # Initialize results
    per_example_verdicts = []
    per_category_scores = {}

    if verbose:
        print(f"Evaluating {len(records)} records...")

    for i, record in enumerate(records):
        if verbose and (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(records)} records")

        prompt_category = record.get('prompt_category', 'unknown')
        generation = record.get('generation', '')
        ground_truth = record.get('ground_truth', '')

        # Get judges for this category
        judge_names = category_judge_map.get(prompt_category, ['classification_judge'])

        # Evaluate with each judge
        example_verdicts = {}
        example_scores = {}

        for judge_name in judge_names:
            judge = registry.get(judge_name)
            if judge is None:
                if verbose:
                    print(f"Warning: Judge '{judge_name}' not found, skipping")
                continue

            try:
                verdict = judge.evaluate(generation, ground_truth)
                example_verdicts[judge_name] = {
                    'category': verdict.category,
                    'score': verdict.score,
                    'schema_valid': verdict.schema_valid,
                    'field_scores': verdict.field_scores,
                    'diffs': verdict.diffs,
                    'hallucinations': verdict.hallucinations,
                    'rationale': verdict.rationale
                }
                example_scores[judge_name] = verdict.score
            except Exception as e:
                if verbose:
                    print(f"Error evaluating with {judge_name}: {e}")
                example_verdicts[judge_name] = {
                    'category': judge_name,
                    'score': 0.0,
                    'schema_valid': False,
                    'field_scores': {},
                    'diffs': {},
                    'hallucinations': [],
                    'rationale': f"Evaluation error: {str(e)}"
                }
                example_scores[judge_name] = 0.0

        # Calculate overall score for this example
        if example_scores:
            overall_score = np.mean(list(example_scores.values()))
        else:
            overall_score = 0.0

        # Store example result
        example_result = {
            'json_key': record.get('json_key', ''),
            'prompt_category': prompt_category,
            'generation': generation,
            'ground_truth': ground_truth,
            'prompt': record.get('prompt', ''),
            'overall_score': overall_score,
            'verdicts': example_verdicts
        }
        per_example_verdicts.append(example_result)

        # Accumulate category scores
        if prompt_category not in per_category_scores:
            per_category_scores[prompt_category] = []
        per_category_scores[prompt_category].append(overall_score)

        # Save checkpoint if requested
        processed = i + 1
        if (
            checkpoint_interval
            and checkpoint_interval > 0
            and checkpoint_callback
            and processed % checkpoint_interval == 0
        ):
            checkpoint_results = {
                'per_example_verdicts': per_example_verdicts.copy(),
                'per_category_scores': {
                    cat: scores.copy() for cat, scores in per_category_scores.items()
                }
            }
            checkpoint_callback(checkpoint_results, processed)

    return {
        'per_example_verdicts': per_example_verdicts,
        'per_category_scores': per_category_scores
    }

def aggregate_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregate results by category and overall, including continuous metrics."""
    per_category_scores = results['per_category_scores']
    per_example_verdicts = results['per_example_verdicts']

    # Collect continuous values per category/field
    continuous_values: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for example in per_example_verdicts:
        category = example.get('prompt_category', 'unknown')
        verdicts = example.get('verdicts', {})
        for verdict in verdicts.values():
            diffs = verdict.get('diffs') or {}
            for field, diff in diffs.items():
                if not isinstance(diff, dict):
                    continue
                if 'abs_err' not in diff and 'within_tolerance' not in diff:
                    continue
                pred_val = _to_float(diff.get('pred'))
                gt_val = _to_float(diff.get('gt'))
                if pred_val is None or gt_val is None:
                    continue
                category_bucket = continuous_values.setdefault(category, {})
                field_bucket = category_bucket.setdefault(field, {'pred': [], 'gt': []})
                field_bucket['pred'].append(pred_val)
                field_bucket['gt'].append(gt_val)

    continuous_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for category, fields in continuous_values.items():
        for field, values in fields.items():
            metrics = _compute_continuous_metrics(values['pred'], values['gt'])
            if metrics and metrics.get('count', 0) > 0:
                continuous_metrics.setdefault(category, {})[field] = metrics

    # Calculate per-category aggregates
    category_aggregates: Dict[str, Dict[str, Any]] = {}
    for category, scores in per_category_scores.items():
        if scores:
            category_stats: Dict[str, Any] = {
                'count': len(scores),
                'mean_score': float(np.mean(scores)),
                'std_score': float(np.std(scores)),
                'min_score': float(np.min(scores)),
                'max_score': float(np.max(scores))
            }
        else:
            category_stats = {
                'count': 0,
                'mean_score': 0.0,
                'std_score': 0.0,
                'min_score': 0.0,
                'max_score': 0.0
            }

        if category in continuous_metrics:
            category_stats['continuous_metrics'] = continuous_metrics[category]

        category_aggregates[category] = category_stats

    # Calculate overall aggregated score using category means
    overall_score = aggregate_scores({
        cat: agg['mean_score']
        for cat, agg in category_aggregates.items()
    })

    return {
        'overall_score': overall_score,
        'category_aggregates': category_aggregates,
        'total_examples': len(per_example_verdicts)
    }

def save_enhanced_csv(results: Dict[str, Any], csv_path: str, verbose: bool = False):
    """Save enhanced CSV with prompt, GT, generation, and all judge outputs."""
    csv_data = []

    for example in results['per_example_verdicts']:
        row = {
            'json_key': example['json_key'],
            'prompt_category': example['prompt_category'],
            'prompt': example['prompt'],
            'ground_truth': example['ground_truth'],
            'generation': example['generation'],
            'overall_score': example['overall_score']
        }

        # Add individual judge scores and rationales
        for judge_name, verdict in example['verdicts'].items():
            row[f'{judge_name}_score'] = verdict['score']
            row[f'{judge_name}_rationale'] = verdict['rationale']

            # Add specific judge outputs
            if verdict.get('hallucinations'):
                row[f'{judge_name}_hallucinations'] = '; '.join(verdict['hallucinations'])

            # Add field scores if available
            if verdict.get('field_scores'):
                for field, score in verdict['field_scores'].items():
                    row[f'{judge_name}_field_{field}_score'] = score

            # Add diffs if available
            if verdict.get('diffs'):
                for field, diff_info in verdict['diffs'].items():
                    if isinstance(diff_info, dict):
                        row[f'{judge_name}_diff_{field}_pred'] = str(diff_info.get('pred', ''))
                        row[f'{judge_name}_diff_{field}_gt'] = str(diff_info.get('gt', ''))

        csv_data.append(row)

    # Create DataFrame and save
    df = pd.DataFrame(csv_data)

    # Reorder columns to put most important ones first
    priority_cols = ['json_key', 'prompt_category', 'prompt', 'ground_truth', 'generation', 'overall_score']
    other_cols = [col for col in df.columns if col not in priority_cols]
    ordered_cols = priority_cols + other_cols
    df = df[ordered_cols]

    df.to_csv(csv_path, index=False)

    if verbose:
        print(f"Saved enhanced CSV to: {csv_path}")
        print(f"CSV shape: {df.shape}")
        print(f"Columns included: {len(df.columns)}")

def save_results(results: Dict[str, Any], aggregates: Dict[str, Any], output_path: str, verbose: bool = False):
    """Save results to output files."""
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save full results
    full_results = {
        'aggregates': aggregates,
        'per_example_verdicts': results['per_example_verdicts']
    }

    with open(output_path, 'w') as f:
        json.dump(full_results, f, indent=2)

    if verbose:
        print(f"Saved full results to: {output_path}")

    # Save summary
    summary_path = output_path.replace('.json', '_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(aggregates, f, indent=2)

    if verbose:
        print(f"Saved summary to: {summary_path}")

    # Save enhanced CSV
    csv_path = output_path.replace('.json', '_enhanced.csv')
    save_enhanced_csv(results, csv_path, verbose)

def print_summary(aggregates: Dict[str, Any], verbose: bool = False):
    """Print evaluation summary."""
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Overall Score: {aggregates['overall_score']:.4f}")
    print(f"Total Examples: {aggregates['total_examples']}")

    print("\nPer-Category Results:")
    print("-"*40)
    for category, stats in aggregates['category_aggregates'].items():
        print(f"{category:<25} | Count: {stats['count']:4} | Mean: {stats['mean_score']:.4f} | Std: {stats['std_score']:.4f}")
        cont_metrics = stats.get('continuous_metrics')
        if cont_metrics:
            for field, metrics in cont_metrics.items():
                mae = metrics.get('mae')
                mae_std = metrics.get('mae_std')
                pearson = metrics.get('pearson')
                spearman = metrics.get('spearman')
                icc = metrics.get('icc')
                mae_str = f"{mae:.3f}" if mae is not None else "n/a"
                mae_std_str = f"{mae_std:.3f}" if mae_std is not None else "n/a"
                pearson_str = f"{pearson:.3f}" if pearson is not None else "n/a"
                spearman_str = f"{spearman:.3f}" if spearman is not None else "n/a"
                icc_str = f"{icc:.3f}" if icc is not None else "n/a"
                print(f"  {field:<22} → MAE {mae_str} ± {mae_std_str} | Pearson {pearson_str} | Spearman {spearman_str} | ICC {icc_str}")

    if verbose:
        print("\nDetailed Statistics:")
        print("-"*40)
        for category, stats in aggregates['category_aggregates'].items():
            print(f"\n{category}:")
            print(f"  Count: {stats['count']}")
            print(f"  Mean:  {stats['mean_score']:.4f}")
            print(f"  Std:   {stats['std_score']:.4f}")
            print(f"  Min:   {stats['min_score']:.4f}")
            print(f"  Max:   {stats['max_score']:.4f}")
            cont_metrics = stats.get('continuous_metrics')
            if cont_metrics:
                print("  Continuous metrics:")
                for field, metrics in cont_metrics.items():
                    mae = metrics.get('mae')
                    mae_std = metrics.get('mae_std')
                    pearson = metrics.get('pearson')
                    spearman = metrics.get('spearman')
                    icc = metrics.get('icc')
                    mae_str = f"{mae:.4f}" if mae is not None else "n/a"
                    mae_std_str = f"{mae_std:.4f}" if mae_std is not None else "n/a"
                    pearson_str = f"{pearson:.4f}" if pearson is not None else "n/a"
                    spearman_str = f"{spearman:.4f}" if spearman is not None else "n/a"
                    icc_str = f"{icc:.4f}" if icc is not None else "n/a"
                    print(f"    - {field}: MAE {mae_str} ± {mae_std_str}, Pearson {pearson_str}, Spearman {spearman_str}, ICC {icc_str}")

def main():
    """Main execution function."""
    args = parse_arguments()

    # Load and merge data
    records = load_and_merge_data(args.json, args.parquet, args.verbose)

    # Sample if requested
    records = sample_data(records, args, args.verbose)

    # Filter by categories if specified
    records = filter_by_categories(records, args.categories, args.verbose)

    checkpoint_interval = (
        args.checkpoint_interval if args.checkpoint_interval and args.checkpoint_interval > 0 else None
    )

    def checkpoint_callback(partial_results: Dict[str, Any], processed: int) -> None:
        partial_aggregates = aggregate_results(partial_results)
        save_results(partial_results, partial_aggregates, args.output, args.verbose)
        if args.verbose:
            print(f"Checkpoint saved after {processed} examples")

    # Evaluate
    results = evaluate_records(
        records,
        verbose=args.verbose,
        checkpoint_interval=checkpoint_interval,
        checkpoint_callback=checkpoint_callback if checkpoint_interval else None
    )

    # Aggregate results
    aggregates = aggregate_results(results)

    # Save results
    save_results(results, aggregates, args.output, args.verbose)

    # Print summary
    print_summary(aggregates, args.verbose)

    return 0

if __name__ == "__main__":
    sys.exit(main())

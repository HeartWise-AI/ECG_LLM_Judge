#!/usr/bin/env python3
"""
Meta script for running LLM-as-a-Judge evaluation on multiple JSON files
and comparing their results.

This script:
1. Discovers all JSON files in data/ folder
2. Runs evaluation on each JSON file with corresponding parquet metadata
3. Saves outputs with unique names based on input filenames
4. Generates comparison reports between evaluations
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def discover_json_files(data_dir: str) -> List[Path]:
    """Discover all JSON files in the data directory."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    json_files = list(data_path.glob("*.json"))
    json_files.sort()
    return json_files


def extract_model_info(json_path: Path) -> Dict[str, str]:
    """Extract model information from JSON filename."""
    filename = json_path.stem

    # Parse filename: ModelName_method_split_type_epoch_X
    # Example: Llama3.2_prefix_tuning_val_generations_epoch_3
    parts = filename.split('_')

    # Find epoch number
    epoch = 'unknown'
    for i, part in enumerate(parts):
        if part == 'epoch' and i + 1 < len(parts):
            epoch = parts[i + 1]
            break

    info = {
        'filename': json_path.name,
        'stem': filename,
        'model': parts[0] if len(parts) > 0 else 'unknown',
        'method': parts[1] if len(parts) > 1 else 'unknown',
        'split': parts[2] if len(parts) > 2 else 'unknown',
        'type': parts[3] if len(parts) > 3 else 'unknown',
        'epoch': epoch
    }

    return info


def run_evaluation(
    json_path: Path,
    parquet_path: Path,
    output_dir: Path,
    sample_size: Optional[int] = None,
    verbose: bool = False,
    checkpoint_interval: Optional[int] = None
) -> Tuple[Path, int]:
    """
    Run judge evaluation on a single JSON file.

    Returns:
        Tuple of (output_path, return_code)
    """
    model_info = extract_model_info(json_path)
    output_name = f"{model_info['stem']}_evaluation.json"
    output_path = output_dir / output_name

    cmd = [
        sys.executable,
        "judge_eval_enhanced.py",
        "--json", str(json_path),
        "--parquet", str(parquet_path),
        "--output", str(output_path)
    ]

    if sample_size:
        cmd.extend(["--sample", str(sample_size)])

    if verbose:
        cmd.append("--verbose")

    if checkpoint_interval:
        cmd.extend(["--checkpoint-interval", str(checkpoint_interval)])

    print(f"\n{'='*80}")
    print(f"Evaluating: {json_path.name}")
    print(f"Model: {model_info['model']}, Epoch: {model_info['epoch']}")
    print(f"Output: {output_path.name}")
    print(f"{'='*80}\n")

    result = subprocess.run(cmd, capture_output=not verbose)

    return output_path, result.returncode


def load_evaluation_results(json_path: Path) -> Dict[str, Any]:
    """Load evaluation results from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


def compare_evaluations(
    results1: Dict[str, Any],
    results2: Dict[str, Any],
    name1: str,
    name2: str
) -> Dict[str, Any]:
    """
    Compare two evaluation results and generate comparison report.

    Args:
        results1: First evaluation results
        results2: Second evaluation results
        name1: Name/identifier for first evaluation
        name2: Name/identifier for second evaluation

    Returns:
        Comparison report dictionary
    """
    agg1 = results1.get('aggregates', {})
    agg2 = results2.get('aggregates', {})

    # Overall comparison
    overall1 = agg1.get('overall_score', 0.0)
    overall2 = agg2.get('overall_score', 0.0)
    overall_diff = overall2 - overall1
    overall_rel_change = (overall_diff / overall1 * 100) if overall1 != 0 else 0.0

    comparison = {
        'evaluation_1': {
            'name': name1,
            'overall_score': overall1,
            'total_examples': agg1.get('total_examples', 0)
        },
        'evaluation_2': {
            'name': name2,
            'overall_score': overall2,
            'total_examples': agg2.get('total_examples', 0)
        },
        'overall_comparison': {
            'absolute_change': overall_diff,
            'relative_change_percent': overall_rel_change,
            'direction': 'IMPROVED' if overall_diff > 0 else 'DECLINED' if overall_diff < 0 else 'UNCHANGED',
            'winner': name2 if overall_diff > 0 else name1 if overall_diff < 0 else 'TIE'
        },
        'category_comparisons': {}
    }

    # Per-category comparison
    cat_agg1 = agg1.get('category_aggregates', {})
    cat_agg2 = agg2.get('category_aggregates', {})

    all_categories = set(cat_agg1.keys()) | set(cat_agg2.keys())

    for category in sorted(all_categories):
        stats1 = cat_agg1.get(category, {})
        stats2 = cat_agg2.get(category, {})

        mean1 = stats1.get('mean_score', 0.0)
        mean2 = stats2.get('mean_score', 0.0)
        std1 = stats1.get('std_score', 0.0)
        std2 = stats2.get('std_score', 0.0)
        count1 = stats1.get('count', 0)
        count2 = stats2.get('count', 0)

        abs_change = mean2 - mean1
        rel_change = (abs_change / mean1 * 100) if mean1 != 0 else 0.0

        cat_comparison = {
            'evaluation_1': {
                'mean_score': mean1,
                'std_score': std1,
                'count': count1
            },
            'evaluation_2': {
                'mean_score': mean2,
                'std_score': std2,
                'count': count2
            },
            'absolute_change': abs_change,
            'relative_change_percent': rel_change,
            'direction': 'IMPROVED' if abs_change > 0 else 'DECLINED' if abs_change < 0 else 'UNCHANGED'
        }

        # Add continuous metrics comparison if available
        cont1 = stats1.get('continuous_metrics', {})
        cont2 = stats2.get('continuous_metrics', {})

        if cont1 or cont2:
            cat_comparison['continuous_metrics'] = {}
            all_fields = set(cont1.keys()) | set(cont2.keys())

            for field in all_fields:
                field_metrics1 = cont1.get(field, {})
                field_metrics2 = cont2.get(field, {})

                cat_comparison['continuous_metrics'][field] = {
                    'evaluation_1': {
                        'mae': field_metrics1.get('mae'),
                        'pearson': field_metrics1.get('pearson'),
                        'spearman': field_metrics1.get('spearman'),
                        'icc': field_metrics1.get('icc')
                    },
                    'evaluation_2': {
                        'mae': field_metrics2.get('mae'),
                        'pearson': field_metrics2.get('pearson'),
                        'spearman': field_metrics2.get('spearman'),
                        'icc': field_metrics2.get('icc')
                    }
                }

        comparison['category_comparisons'][category] = cat_comparison

    return comparison


def generate_comparison_csv(
    comparison: Dict[str, Any],
    output_path: Path
):
    """Generate CSV comparison report."""
    rows = []

    # Overall row
    overall = comparison['overall_comparison']
    eval1 = comparison['evaluation_1']
    eval2 = comparison['evaluation_2']

    rows.append({
        'Category': 'OVERALL',
        'Sample_Count': max(eval1['total_examples'], eval2['total_examples']),
        f"{eval1['name']}_Score": eval1['overall_score'],
        f"{eval2['name']}_Score": eval2['overall_score'],
        'Absolute_Change': overall['absolute_change'],
        'Relative_Change_%': overall['relative_change_percent'],
        'Direction': overall['direction'],
        'Winner': overall['winner']
    })

    # Category rows
    for category, cat_comp in comparison['category_comparisons'].items():
        row = {
            'Category': category,
            'Sample_Count': max(cat_comp['evaluation_1']['count'], cat_comp['evaluation_2']['count']),
            f"{eval1['name']}_Mean": cat_comp['evaluation_1']['mean_score'],
            f"{eval1['name']}_Std": cat_comp['evaluation_1']['std_score'],
            f"{eval2['name']}_Mean": cat_comp['evaluation_2']['mean_score'],
            f"{eval2['name']}_Std": cat_comp['evaluation_2']['std_score'],
            'Absolute_Change': cat_comp['absolute_change'],
            'Relative_Change_%': cat_comp['relative_change_percent'],
            'Direction': cat_comp['direction']
        }

        # Add continuous metrics if available
        cont_metrics = cat_comp.get('continuous_metrics', {})
        if cont_metrics:
            for field, metrics in cont_metrics.items():
                m1 = metrics['evaluation_1']
                m2 = metrics['evaluation_2']

                row[f'{field}_MAE_1'] = m1.get('mae')
                row[f'{field}_MAE_2'] = m2.get('mae')
                row[f'{field}_Pearson_1'] = m1.get('pearson')
                row[f'{field}_Pearson_2'] = m2.get('pearson')
                row[f'{field}_ICC_1'] = m1.get('icc')
                row[f'{field}_ICC_2'] = m2.get('icc')

        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, float_format='%.4f')
    print(f"Saved comparison CSV to: {output_path}")


def print_comparison_summary(comparison: Dict[str, Any]):
    """Print comparison summary to console."""
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)

    eval1 = comparison['evaluation_1']
    eval2 = comparison['evaluation_2']
    overall = comparison['overall_comparison']

    print(f"\nEvaluation 1: {eval1['name']}")
    print(f"  Overall Score: {eval1['overall_score']:.4f}")
    print(f"  Total Examples: {eval1['total_examples']}")

    print(f"\nEvaluation 2: {eval2['name']}")
    print(f"  Overall Score: {eval2['overall_score']:.4f}")
    print(f"  Total Examples: {eval2['total_examples']}")

    print(f"\nOverall Comparison:")
    print(f"  Absolute Change: {overall['absolute_change']:+.4f}")
    print(f"  Relative Change: {overall['relative_change_percent']:+.2f}%")
    print(f"  Direction: {overall['direction']}")
    print(f"  Winner: {overall['winner']}")

    print("\nTop 5 Improved Categories:")
    print("-"*80)

    cat_comps = comparison['category_comparisons']
    sorted_cats = sorted(
        cat_comps.items(),
        key=lambda x: x[1]['absolute_change'],
        reverse=True
    )

    for category, cat_comp in sorted_cats[:5]:
        print(f"  {category:<30} {cat_comp['absolute_change']:+.4f} ({cat_comp['relative_change_percent']:+.2f}%)")

    print("\nTop 5 Declined Categories:")
    print("-"*80)

    for category, cat_comp in sorted_cats[-5:]:
        print(f"  {category:<30} {cat_comp['absolute_change']:+.4f} ({cat_comp['relative_change_percent']:+.2f}%)")

    print("\n" + "="*80)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Meta script for comparing multiple LLM-as-a-Judge evaluations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run evaluation on all JSON files in data/ folder
  python run_comparison.py --parquet /path/to/metadata.parquet

  # Run with custom data directory and sample size
  python run_comparison.py \\
    --data-dir ./data \\
    --parquet /path/to/metadata.parquet \\
    --sample 1000 \\
    --output-dir ./results

  # Skip evaluation and only compare existing results
  python run_comparison.py --skip-eval --output-dir ./results
        """
    )

    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory containing JSON generation files (default: data)"
    )
    parser.add_argument(
        "--parquet",
        help="Path to parquet metadata file (required unless --skip-eval)"
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory for evaluation outputs (default: output)"
    )
    parser.add_argument(
        "--sample",
        type=int,
        help="Sample size for evaluation (default: use all data)"
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip evaluation and only run comparison on existing results"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        help="Save partial evaluation outputs after every N examples (default: disabled)"
    )

    return parser.parse_args()


def main():
    """Main execution function."""
    args = parse_arguments()

    # Setup paths
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover JSON files
    print(f"Discovering JSON files in: {data_dir}")
    json_files = discover_json_files(data_dir)

    if not json_files:
        print(f"No JSON files found in {data_dir}")
        return 1

    print(f"Found {len(json_files)} JSON files:")
    for json_file in json_files:
        model_info = extract_model_info(json_file)
        print(f"  - {json_file.name} (Model: {model_info['model']}, Epoch: {model_info['epoch']})")

    evaluation_results = []

    # Run evaluations
    if not args.skip_eval:
        if not args.parquet:
            print("\nError: --parquet is required when not using --skip-eval")
            return 1

        parquet_path = Path(args.parquet)
        if not parquet_path.exists():
            print(f"\nError: Parquet file not found: {parquet_path}")
            return 1

        print(f"\nUsing metadata: {parquet_path}")
        print(f"Sample size: {args.sample if args.sample else 'ALL'}")

        # Run evaluation for each JSON file
        for json_file in json_files:
            output_path, return_code = run_evaluation(
                json_file,
                parquet_path,
                output_dir,
                sample_size=args.sample,
                verbose=args.verbose,
                checkpoint_interval=args.checkpoint_interval
            )

            if return_code != 0:
                print(f"Warning: Evaluation failed for {json_file.name} (return code: {return_code})")
                continue

            # Load results
            results = load_evaluation_results(output_path)
            model_info = extract_model_info(json_file)

            evaluation_results.append({
                'json_file': json_file,
                'output_path': output_path,
                'model_info': model_info,
                'results': results
            })
    else:
        # Load existing evaluation results
        print("\nSkipping evaluation, loading existing results...")

        for json_file in json_files:
            model_info = extract_model_info(json_file)
            output_name = f"{model_info['stem']}_evaluation.json"
            output_path = output_dir / output_name

            if not output_path.exists():
                print(f"Warning: Results not found for {json_file.name}, skipping")
                continue

            results = load_evaluation_results(output_path)

            evaluation_results.append({
                'json_file': json_file,
                'output_path': output_path,
                'model_info': model_info,
                'results': results
            })

    # Compare evaluations (pairwise)
    if len(evaluation_results) < 2:
        print("\nNeed at least 2 successful evaluations to compare")
        return 0

    print(f"\n{'='*80}")
    print(f"COMPARING {len(evaluation_results)} EVALUATIONS")
    print(f"{'='*80}")

    # Compare all pairs
    for i in range(len(evaluation_results)):
        for j in range(i + 1, len(evaluation_results)):
            eval1 = evaluation_results[i]
            eval2 = evaluation_results[j]

            name1 = f"{eval1['model_info']['model']}_E{eval1['model_info']['epoch']}"
            name2 = f"{eval2['model_info']['model']}_E{eval2['model_info']['epoch']}"

            print(f"\nComparing: {name1} vs {name2}")

            comparison = compare_evaluations(
                eval1['results'],
                eval2['results'],
                name1,
                name2
            )

            # Save comparison report
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            comparison_json = output_dir / f"comparison_{name1}_vs_{name2}_{timestamp}.json"
            comparison_csv = output_dir / f"comparison_{name1}_vs_{name2}_{timestamp}.csv"

            with open(comparison_json, 'w') as f:
                json.dump(comparison, f, indent=2)
            print(f"Saved comparison JSON to: {comparison_json}")

            generate_comparison_csv(comparison, comparison_csv)
            print_comparison_summary(comparison)

    print(f"\n{'='*80}")
    print("COMPARISON COMPLETE")
    print(f"{'='*80}")
    print(f"All outputs saved to: {output_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

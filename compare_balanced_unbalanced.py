#!/usr/bin/env python3
"""
Compare balanced (N9T9A8J9) vs unbalanced (AV30B569) dataset training
for specific categories: AFib risk, structural heart disease, LVEF, culprit artery, ACS
"""

import pandas as pd
import re
import numpy as np
from collections import defaultdict

# File paths
UNBALANCED_CSV = "/volume/LLM_JUDGE/runs/av30b569/results_av30b569_fixed_20251206_enhanced.csv"
BALANCED_CSV = "/volume/LLM_JUDGE/runs/n9t9a8j9/judge_results_llama_enhanced.csv"

def load_data():
    """Load both CSV files"""
    unbalanced = pd.read_csv(UNBALANCED_CSV)
    balanced = pd.read_csv(BALANCED_CSV)
    return unbalanced, balanced

def extract_afib_risk(text):
    """Extract AFib risk level from text"""
    if pd.isna(text):
        return None
    text = str(text).lower()

    # High risk patterns
    if re.search(r'high risk|high-risk|within.{0,20}(2|two) years', text, re.I):
        return 'high'
    # Moderate/Intermediate risk patterns
    if re.search(r'moderate|intermediate|within 5 years but not within 2', text, re.I):
        return 'intermediate'
    # Low risk patterns
    if re.search(r'low risk|low-risk|unlikely', text, re.I):
        return 'low'
    return None

def extract_structural_hd(text):
    """Extract structural heart disease status"""
    if pd.isna(text):
        return None
    text = str(text).lower()

    # Yes patterns
    if re.search(r'^yes|present|structural heart disease is present', text, re.I):
        return 'present'
    # No patterns
    if re.search(r'^no|absent|no structural heart disease|not detected', text, re.I):
        return 'absent'
    return None

def extract_lvef(text):
    """Extract LVEF value from text"""
    if pd.isna(text):
        return None
    text = str(text)

    # Match patterns like "55%", "is 55%", "EF: 55"
    match = re.search(r'(\d{1,2})(?:\s*%|\s*percent)', text)
    if match:
        return int(match.group(1))
    return None

def extract_culprit_artery(text):
    """Extract culprit artery from text"""
    if pd.isna(text):
        return None
    text = str(text).upper()

    # Check for each artery
    arteries = []
    if re.search(r'\bRCA\b|RIGHT CORONARY', text):
        arteries.append('RCA')
    if re.search(r'\bLCX\b|LEFT CIRCUMFLEX|CIRCUMFLEX', text):
        arteries.append('LCX')
    if re.search(r'\bLAD\b|LEFT ANTERIOR DESCENDING', text):
        arteries.append('LAD')

    if len(arteries) == 1:
        return arteries[0]
    elif len(arteries) > 1:
        return ','.join(arteries)
    return None

def extract_acs_status(text):
    """Extract ACS status"""
    if pd.isna(text):
        return None
    text = str(text).lower()

    # No occlusion
    if re.search(r'no -|without acute|no acute|no obstructive|normal coronary|no evidence', text, re.I):
        return 'no_occlusion'
    # Complete occlusion
    if re.search(r'complete.*occlusion|total occlusion|stemi|acute.*complete', text, re.I):
        return 'complete_occlusion'
    # Incomplete/partial occlusion
    if re.search(r'incomplete|partial|nstemi|non-st|partial occlusion', text, re.I):
        return 'incomplete_occlusion'
    # General yes
    if re.search(r'^yes', text, re.I):
        return 'occlusion_present'
    return None

def compute_metrics(predictions, ground_truths, classes):
    """Compute TP, FP, TN, FN for each class"""
    metrics = {}

    for cls in classes:
        tp = sum(1 for p, g in zip(predictions, ground_truths) if p == cls and g == cls)
        fp = sum(1 for p, g in zip(predictions, ground_truths) if p == cls and g != cls)
        fn = sum(1 for p, g in zip(predictions, ground_truths) if p != cls and g == cls)
        tn = sum(1 for p, g in zip(predictions, ground_truths) if p != cls and g != cls)

        # Accuracy for this class
        total = tp + fp + fn + tn
        accuracy = (tp + tn) / total if total > 0 else 0

        # Precision, Recall, F1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        metrics[cls] = {
            'TP': tp,
            'FP': fp,
            'TN': tn,
            'FN': fn,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1': f1
        }

    # Overall accuracy
    correct = sum(1 for p, g in zip(predictions, ground_truths) if p == g)
    total = len(predictions)
    metrics['_overall'] = {
        'correct': correct,
        'total': total,
        'accuracy': correct / total if total > 0 else 0
    }

    return metrics

def analyze_afib_risk(df, name):
    """Analyze AFib risk predictions"""
    print(f"\n{'='*60}")
    print(f"AFib Risk Analysis - {name}")
    print(f"{'='*60}")

    # Filter for afib_risk category
    afib_df = df[df['prompt_category'] == 'afib_risk'].copy()
    print(f"Total AFib risk samples: {len(afib_df)}")

    # Extract predictions and ground truths
    predictions = []
    ground_truths = []

    for _, row in afib_df.iterrows():
        pred = extract_afib_risk(row['generation'])
        gt = extract_afib_risk(row['ground_truth'])
        if pred and gt:
            predictions.append(pred)
            ground_truths.append(gt)

    print(f"Valid pairs extracted: {len(predictions)}")

    # Class distribution
    print("\nClass distribution (Ground Truth):")
    for cls in ['low', 'intermediate', 'high']:
        count = ground_truths.count(cls)
        print(f"  {cls}: {count} ({count/len(ground_truths)*100:.1f}%)")

    print("\nClass distribution (Predictions):")
    for cls in ['low', 'intermediate', 'high']:
        count = predictions.count(cls)
        print(f"  {cls}: {count} ({count/len(predictions)*100:.1f}%)")

    # Compute metrics
    metrics = compute_metrics(predictions, ground_truths, ['low', 'intermediate', 'high'])

    print(f"\nOverall Accuracy: {metrics['_overall']['accuracy']*100:.2f}% ({metrics['_overall']['correct']}/{metrics['_overall']['total']})")

    print("\nPer-class metrics:")
    print(f"{'Class':<15} {'TP':>5} {'FP':>5} {'TN':>5} {'FN':>5} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 75)
    for cls in ['low', 'intermediate', 'high']:
        m = metrics[cls]
        print(f"{cls:<15} {m['TP']:>5} {m['FP']:>5} {m['TN']:>5} {m['FN']:>5} {m['Precision']*100:>9.1f}% {m['Recall']*100:>9.1f}% {m['F1']*100:>9.1f}%")

    return metrics

def analyze_structural_hd(df, name):
    """Analyze structural heart disease predictions"""
    print(f"\n{'='*60}")
    print(f"Structural Heart Disease Analysis - {name}")
    print(f"{'='*60}")

    # Filter for structural_heart_disease category
    shd_df = df[df['prompt_category'] == 'structural_heart_disease'].copy()
    print(f"Total structural HD samples: {len(shd_df)}")

    # Extract predictions and ground truths
    predictions = []
    ground_truths = []

    for _, row in shd_df.iterrows():
        pred = extract_structural_hd(row['generation'])
        gt = extract_structural_hd(row['ground_truth'])
        if pred and gt:
            predictions.append(pred)
            ground_truths.append(gt)

    print(f"Valid pairs extracted: {len(predictions)}")

    # Class distribution
    print("\nClass distribution (Ground Truth):")
    for cls in ['present', 'absent']:
        count = ground_truths.count(cls)
        print(f"  {cls}: {count} ({count/len(ground_truths)*100:.1f}%)")

    print("\nClass distribution (Predictions):")
    for cls in ['present', 'absent']:
        count = predictions.count(cls)
        print(f"  {cls}: {count} ({count/len(predictions)*100:.1f}%)")

    # Compute metrics
    metrics = compute_metrics(predictions, ground_truths, ['present', 'absent'])

    print(f"\nOverall Accuracy: {metrics['_overall']['accuracy']*100:.2f}% ({metrics['_overall']['correct']}/{metrics['_overall']['total']})")

    print("\nPer-class metrics (Present = Positive class):")
    print(f"{'Class':<15} {'TP':>5} {'FP':>5} {'TN':>5} {'FN':>5} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 75)
    for cls in ['present', 'absent']:
        m = metrics[cls]
        print(f"{cls:<15} {m['TP']:>5} {m['FP']:>5} {m['TN']:>5} {m['FN']:>5} {m['Precision']*100:>9.1f}% {m['Recall']*100:>9.1f}% {m['F1']*100:>9.1f}%")

    return metrics

def analyze_lvef(df, name):
    """Analyze LVEF predictions with 40% cutoff"""
    print(f"\n{'='*60}")
    print(f"LVEF Analysis (40% cutoff) - {name}")
    print(f"{'='*60}")

    # Filter for lvef category
    lvef_df = df[df['prompt_category'] == 'lvef'].copy()
    print(f"Total LVEF samples: {len(lvef_df)}")

    # Try to get numeric values from dedicated columns first
    pred_values = []
    gt_values = []

    for _, row in lvef_df.iterrows():
        # Try dedicated columns first
        pred_val = None
        gt_val = None

        if 'lvef_judge_diff_lvef_pred' in df.columns and pd.notna(row.get('lvef_judge_diff_lvef_pred')):
            try:
                pred_val = float(row['lvef_judge_diff_lvef_pred'])
            except:
                pass
        if 'lvef_judge_diff_lvef_gt' in df.columns and pd.notna(row.get('lvef_judge_diff_lvef_gt')):
            try:
                gt_val = float(row['lvef_judge_diff_lvef_gt'])
            except:
                pass

        # Fall back to text extraction
        if pred_val is None:
            pred_val = extract_lvef(row['generation'])
        if gt_val is None:
            gt_val = extract_lvef(row['ground_truth'])

        if pred_val is not None and gt_val is not None:
            pred_values.append(pred_val)
            gt_values.append(gt_val)

    print(f"Valid pairs extracted: {len(pred_values)}")

    # Binary classification based on 40% cutoff
    # < 40% = reduced/abnormal, >= 40% = normal/preserved
    pred_classes = ['reduced' if v < 40 else 'preserved' for v in pred_values]
    gt_classes = ['reduced' if v < 40 else 'preserved' for v in gt_values]

    # Distribution
    print("\nContinuous LVEF distribution:")
    print(f"  Ground Truth: mean={np.mean(gt_values):.1f}%, std={np.std(gt_values):.1f}%, range={min(gt_values):.0f}-{max(gt_values):.0f}%")
    print(f"  Predictions:  mean={np.mean(pred_values):.1f}%, std={np.std(pred_values):.1f}%, range={min(pred_values):.0f}-{max(pred_values):.0f}%")

    print("\nBinary class distribution (40% cutoff):")
    print("Ground Truth:")
    for cls in ['reduced', 'preserved']:
        count = gt_classes.count(cls)
        print(f"  {cls} (<40% / >=40%): {count} ({count/len(gt_classes)*100:.1f}%)")
    print("Predictions:")
    for cls in ['reduced', 'preserved']:
        count = pred_classes.count(cls)
        print(f"  {cls} (<40% / >=40%): {count} ({count/len(pred_classes)*100:.1f}%)")

    # Compute metrics (reduced = positive, preserved = negative)
    metrics = compute_metrics(pred_classes, gt_classes, ['reduced', 'preserved'])

    print(f"\nOverall Accuracy: {metrics['_overall']['accuracy']*100:.2f}% ({metrics['_overall']['correct']}/{metrics['_overall']['total']})")

    print("\nBinary metrics (Reduced LVEF <40% as positive class):")
    print(f"{'Class':<15} {'TP':>5} {'FP':>5} {'TN':>5} {'FN':>5} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 75)
    for cls in ['reduced', 'preserved']:
        m = metrics[cls]
        print(f"{cls:<15} {m['TP']:>5} {m['FP']:>5} {m['TN']:>5} {m['FN']:>5} {m['Precision']*100:>9.1f}% {m['Recall']*100:>9.1f}% {m['F1']*100:>9.1f}%")

    # Continuous metrics
    mae = np.mean(np.abs(np.array(pred_values) - np.array(gt_values)))
    correlation = np.corrcoef(pred_values, gt_values)[0, 1] if len(pred_values) > 1 else 0
    print(f"\nContinuous metrics:")
    print(f"  MAE: {mae:.2f}%")
    print(f"  Correlation: {correlation:.3f}")

    metrics['_continuous'] = {'mae': mae, 'correlation': correlation}

    return metrics

def analyze_culprit_artery(df, name):
    """Analyze culprit artery predictions"""
    print(f"\n{'='*60}")
    print(f"Culprit Artery Analysis - {name}")
    print(f"{'='*60}")

    # Filter for acs_severity or culprit_artery category
    artery_df = df[df['prompt_category'].isin(['acs_severity', 'culprit_artery'])].copy()
    print(f"Total ACS/culprit samples: {len(artery_df)}")

    # Extract culprit artery from generation and ground truth
    predictions = []
    ground_truths = []

    for _, row in artery_df.iterrows():
        pred = extract_culprit_artery(row['generation'])
        gt = extract_culprit_artery(row['ground_truth'])
        if pred and gt:
            predictions.append(pred)
            ground_truths.append(gt)

    print(f"Samples with identified arteries: {len(predictions)}")

    if len(predictions) == 0:
        print("No culprit artery data found in this dataset")
        return {}

    # Get all unique arteries
    all_arteries = set(predictions + ground_truths)
    simple_arteries = ['RCA', 'LCX', 'LAD']

    print("\nClass distribution (Ground Truth):")
    for cls in simple_arteries:
        count = sum(1 for g in ground_truths if cls in g)
        print(f"  {cls}: {count}")

    print("\nClass distribution (Predictions):")
    for cls in simple_arteries:
        count = sum(1 for p in predictions if cls in p)
        print(f"  {cls}: {count}")

    # Compute metrics for simple classification (exact match)
    metrics = {}
    correct = sum(1 for p, g in zip(predictions, ground_truths) if p == g)
    total = len(predictions)

    print(f"\nExact match accuracy: {correct/total*100:.2f}% ({correct}/{total})")

    # Per-artery metrics (for single-artery cases)
    single_preds = [p for p in predictions if ',' not in p]
    single_gts = [g for g in ground_truths if ',' not in g]

    if len(single_preds) > 0:
        metrics = compute_metrics(single_preds, single_gts, simple_arteries)

        print("\nPer-artery metrics (single artery cases only):")
        print(f"{'Artery':<10} {'TP':>5} {'FP':>5} {'TN':>5} {'FN':>5} {'Precision':>10} {'Recall':>10} {'F1':>10}")
        print("-" * 70)
        for cls in simple_arteries:
            if cls in metrics:
                m = metrics[cls]
                print(f"{cls:<10} {m['TP']:>5} {m['FP']:>5} {m['TN']:>5} {m['FN']:>5} {m['Precision']*100:>9.1f}% {m['Recall']*100:>9.1f}% {m['F1']*100:>9.1f}%")

    return metrics

def analyze_acs(df, name):
    """Analyze ACS severity predictions"""
    print(f"\n{'='*60}")
    print(f"ACS Severity Analysis - {name}")
    print(f"{'='*60}")

    # Filter for acs_severity category
    acs_df = df[df['prompt_category'] == 'acs_severity'].copy()
    print(f"Total ACS samples: {len(acs_df)}")

    # Extract ACS status
    predictions = []
    ground_truths = []

    for _, row in acs_df.iterrows():
        pred = extract_acs_status(row['generation'])
        gt = extract_acs_status(row['ground_truth'])
        if pred and gt:
            predictions.append(pred)
            ground_truths.append(gt)

    print(f"Valid pairs extracted: {len(predictions)}")

    if len(predictions) == 0:
        print("No valid ACS data found")
        return {}

    # Get unique classes
    all_classes = list(set(predictions + ground_truths))

    print("\nClass distribution (Ground Truth):")
    for cls in all_classes:
        count = ground_truths.count(cls)
        print(f"  {cls}: {count} ({count/len(ground_truths)*100:.1f}%)")

    print("\nClass distribution (Predictions):")
    for cls in all_classes:
        count = predictions.count(cls)
        print(f"  {cls}: {count} ({count/len(predictions)*100:.1f}%)")

    # Compute metrics
    metrics = compute_metrics(predictions, ground_truths, all_classes)

    print(f"\nOverall Accuracy: {metrics['_overall']['accuracy']*100:.2f}% ({metrics['_overall']['correct']}/{metrics['_overall']['total']})")

    # Binary: Occlusion present vs absent
    pred_binary = ['occlusion' if 'occlusion' in p and p != 'no_occlusion' else 'no_occlusion' for p in predictions]
    gt_binary = ['occlusion' if 'occlusion' in g and g != 'no_occlusion' else 'no_occlusion' for g in ground_truths]

    binary_metrics = compute_metrics(pred_binary, gt_binary, ['occlusion', 'no_occlusion'])

    print("\nBinary classification (Occlusion present vs absent):")
    print(f"Accuracy: {binary_metrics['_overall']['accuracy']*100:.2f}%")
    print(f"{'Class':<15} {'TP':>5} {'FP':>5} {'TN':>5} {'FN':>5} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 75)
    for cls in ['occlusion', 'no_occlusion']:
        if cls in binary_metrics:
            m = binary_metrics[cls]
            print(f"{cls:<15} {m['TP']:>5} {m['FP']:>5} {m['TN']:>5} {m['FN']:>5} {m['Precision']*100:>9.1f}% {m['Recall']*100:>9.1f}% {m['F1']*100:>9.1f}%")

    return metrics

def create_summary_comparison(unbalanced_metrics, balanced_metrics, category_name):
    """Create a summary comparison between balanced and unbalanced"""
    print(f"\n{'='*80}")
    print(f"COMPARISON SUMMARY: {category_name}")
    print(f"{'='*80}")
    print(f"{'Metric':<30} {'Unbalanced (AV30B569)':>22} {'Balanced (N9T9A8J9)':>22} {'Difference':>12}")
    print("-" * 88)

    if '_overall' in unbalanced_metrics and '_overall' in balanced_metrics:
        u_acc = unbalanced_metrics['_overall'].get('accuracy', 0) * 100
        b_acc = balanced_metrics['_overall'].get('accuracy', 0) * 100
        diff = b_acc - u_acc
        print(f"{'Overall Accuracy':<30} {u_acc:>21.2f}% {b_acc:>21.2f}% {diff:>+11.2f}%")

def main():
    print("Loading data...")
    unbalanced_df, balanced_df = load_data()

    print(f"Unbalanced (AV30B569): {len(unbalanced_df)} samples")
    print(f"Balanced (N9T9A8J9): {len(balanced_df)} samples")

    # Show available categories
    print("\nCategories in Unbalanced:")
    print(unbalanced_df['prompt_category'].value_counts().to_string())
    print("\nCategories in Balanced:")
    print(balanced_df['prompt_category'].value_counts().to_string())

    # Run all analyses
    results = {}

    # AFib Risk
    results['afib_unbalanced'] = analyze_afib_risk(unbalanced_df, "Unbalanced (AV30B569)")
    results['afib_balanced'] = analyze_afib_risk(balanced_df, "Balanced (N9T9A8J9)")
    create_summary_comparison(results['afib_unbalanced'], results['afib_balanced'], "AFib Risk")

    # Structural Heart Disease
    results['shd_unbalanced'] = analyze_structural_hd(unbalanced_df, "Unbalanced (AV30B569)")
    results['shd_balanced'] = analyze_structural_hd(balanced_df, "Balanced (N9T9A8J9)")
    create_summary_comparison(results['shd_unbalanced'], results['shd_balanced'], "Structural Heart Disease")

    # LVEF
    results['lvef_unbalanced'] = analyze_lvef(unbalanced_df, "Unbalanced (AV30B569)")
    results['lvef_balanced'] = analyze_lvef(balanced_df, "Balanced (N9T9A8J9)")
    create_summary_comparison(results['lvef_unbalanced'], results['lvef_balanced'], "LVEF (40% cutoff)")

    # Culprit Artery
    results['artery_unbalanced'] = analyze_culprit_artery(unbalanced_df, "Unbalanced (AV30B569)")
    results['artery_balanced'] = analyze_culprit_artery(balanced_df, "Balanced (N9T9A8J9)")

    # ACS
    results['acs_unbalanced'] = analyze_acs(unbalanced_df, "Unbalanced (AV30B569)")
    results['acs_balanced'] = analyze_acs(balanced_df, "Balanced (N9T9A8J9)")
    create_summary_comparison(results['acs_unbalanced'], results['acs_balanced'], "ACS Severity")

    # Final Summary Table
    print("\n" + "="*90)
    print("FINAL SUMMARY: BALANCED vs UNBALANCED TRAINING")
    print("="*90)
    print(f"\n{'Category':<25} {'Metric':<20} {'Unbalanced':>15} {'Balanced':>15} {'Delta':>12}")
    print("-" * 90)

    summary_data = [
        ('AFib Risk', 'Overall Accuracy',
         results['afib_unbalanced'].get('_overall', {}).get('accuracy', 0),
         results['afib_balanced'].get('_overall', {}).get('accuracy', 0)),
        ('Structural HD', 'Overall Accuracy',
         results['shd_unbalanced'].get('_overall', {}).get('accuracy', 0),
         results['shd_balanced'].get('_overall', {}).get('accuracy', 0)),
        ('LVEF (40% cutoff)', 'Binary Accuracy',
         results['lvef_unbalanced'].get('_overall', {}).get('accuracy', 0),
         results['lvef_balanced'].get('_overall', {}).get('accuracy', 0)),
        ('LVEF', 'MAE',
         results['lvef_unbalanced'].get('_continuous', {}).get('mae', 0),
         results['lvef_balanced'].get('_continuous', {}).get('mae', 0)),
        ('ACS', 'Overall Accuracy',
         results['acs_unbalanced'].get('_overall', {}).get('accuracy', 0),
         results['acs_balanced'].get('_overall', {}).get('accuracy', 0)),
    ]

    for category, metric, unbal, bal in summary_data:
        if 'MAE' in metric:
            delta = bal - unbal  # For MAE, lower is better
            print(f"{category:<25} {metric:<20} {unbal:>14.2f}% {bal:>14.2f}% {delta:>+11.2f}%")
        else:
            delta = (bal - unbal) * 100
            print(f"{category:<25} {metric:<20} {unbal*100:>14.2f}% {bal*100:>14.2f}% {delta:>+11.2f}%")

    print("\n" + "="*90)
    print("Positive delta = Balanced training performed better")
    print("Negative delta = Unbalanced training performed better")
    print("="*90)

if __name__ == "__main__":
    main()

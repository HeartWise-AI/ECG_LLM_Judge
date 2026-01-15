"""
Utilities for merging generation JSON with parquet metadata.
Handles merging on .npy basename against Waveform_psapath.
"""

import os
import json
import re
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path


def infer_category_from_question(question: str) -> str:
    """
    Infer the prompt_category from the question text.

    This is critical to prevent mismatches where e.g., json_interpretation
    samples get matched to LVEF parquet rows for the same waveform.

    Args:
        question: The question/prompt text

    Returns:
        Inferred category string
    """
    if not question:
        return "unknown"

    q_lower = question.lower()

    # JSON interpretation - check first as it's very specific
    if any(x in q_lower for x in [
        'json', 'structured', 'keys rhythm', 'keys conduction',
        'return ecg findings as json', 'provide structured'
    ]):
        return "json_interpretation"

    # LVEF - ejection fraction questions
    if any(x in q_lower for x in [
        'ejection fraction', 'lvef', 'left ventricular function',
        "patient's ef", 'ventricular ejection'
    ]):
        return "lvef"

    # AFib risk
    if any(x in q_lower for x in [
        'afib risk', 'atrial fibrillation risk', 'future afib',
        'risk of developing atrial fibrillation', 'af risk'
    ]):
        return "afib_risk"

    # ACS severity
    if any(x in q_lower for x in [
        'acs severity', 'acute coronary', 'coronary syndrome severity',
        'stemi', 'nstemi'
    ]):
        return "acs_severity"

    # Culprit artery
    if any(x in q_lower for x in [
        'culprit artery', 'culprit vessel', 'which artery',
        'coronary artery', 'lad', 'lcx', 'rca'
    ]):
        return "culprit_artery"

    # Structural heart disease
    if any(x in q_lower for x in [
        'structural heart', 'structural disease', 'echocardiography',
        'shd', 'cardiomyopathy'
    ]):
        return "structural_heart_disease"

    # ECG intervals
    if any(x in q_lower for x in [
        'pr interval', 'qt interval', 'qrs duration', 'qtc',
        'intervals', 'heart rate'
    ]) and 'json' not in q_lower:
        return "ecg_interval"

    # Classification - is this normal/abnormal
    if any(x in q_lower for x in [
        'is this a normal', 'is there anything wrong',
        'classify', 'abnormal', 'pathological'
    ]):
        return "classification"

    # Urgency
    if any(x in q_lower for x in [
        'urgency', 'urgent', 'emergency', 'immediate'
    ]):
        return "urgency_assessment"

    # Localization questions
    if 'st elevation' in q_lower or 'st-elevation' in q_lower:
        return "localization_st_elevation"
    if 'st depression' in q_lower or 'st-depression' in q_lower:
        return "localization_st_depression"
    if 'q wave' in q_lower or 'q-wave' in q_lower:
        return "localization_q_wave"
    if 't wave' in q_lower or 't-wave' in q_lower:
        return "localization_t_wave"
    if 'qrs axis' in q_lower or 'axis deviation' in q_lower:
        return "localization_qrs_axis"

    # Category-specific questions
    if 'rhythm' in q_lower:
        return "category_rhythm"
    if 'infarct' in q_lower or 'ischemia' in q_lower:
        return "category_infarct_ischemia"
    if 'conduction' in q_lower or 'block' in q_lower:
        return "category_conduction"
    if 'chamber' in q_lower or 'enlargement' in q_lower:
        return "category_chamber_enlargement"
    if 'pericarditis' in q_lower:
        return "category_pericarditis"

    # General interpretation - default for open-ended questions
    if any(x in q_lower for x in [
        'analysis', 'interpret', 'findings', 'what is your',
        'describe', 'ecg shows', 'tell me about'
    ]):
        return "interpretation"

    return "unknown"

def load_generations_json(json_path: str, generation_key: str = "Generation") -> Dict[str, Any]:
    """Load generations JSON file and normalize structure.

    Args:
        json_path: Path to JSON file
        generation_key: Key to use for generation field (e.g., "Generation", "raw_decoded", "generated_answer")

    Returns:
        Dictionary with normalized structure
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Handle checkpoint format with 'results' list
    if isinstance(data, dict) and 'results' in data and isinstance(data['results'], list):
        result = {}
        for idx, item in enumerate(data['results']):
            if not isinstance(item, dict):
                continue

            # Use unique index-based key to avoid overwrites when same waveform has multiple questions
            # This ensures each question/prompt gets its own entry
            waveform_path = item.get('waveform_path', item.get('waveform_id', ''))
            category = item.get('category', '')

            # Create unique key: index is guaranteed unique
            key = f"idx_{idx}"

            # Store waveform path separately for matching
            result[key] = {
                "Generation": item.get(generation_key, item.get("generated_answer", "")),
                "Ground truth": item.get("reference_answer", item.get("Ground truth", "")),
                "Prompt": item.get("question", item.get("Question", item.get("Prompt", ""))),
                "_waveform_path": waveform_path,  # Store for matching
                "_category": category  # Store category for potential filtering
            }
        return result

    # Handle different JSON structures
    if isinstance(data, dict):
        # Check if it's already in the expected format
        first_key = next(iter(data.keys()))
        first_value = data[first_key]

        if isinstance(first_value, dict) and "Generation" in first_value:
            # Already in expected format
            return data
        elif isinstance(first_value, list) and len(first_value) > 0 and isinstance(first_value[0], dict):
            # Nested list format: each key maps to a list of Q&A pairs
            # Example: {"waveform.npy": [{"Question": ..., "Generation": ..., "Ground truth": ..., "Category": ...}, ...]}
            result = {}
            for waveform_key, qa_list in data.items():
                if not isinstance(qa_list, list):
                    continue
                for i, qa in enumerate(qa_list):
                    if not isinstance(qa, dict):
                        continue
                    # Create unique key for each Q&A pair
                    flat_key = f"{waveform_key}_{i}"
                    result[flat_key] = {
                        "Generation": qa.get(generation_key, qa.get("Generation", "")),
                        "Ground truth": qa.get("Ground truth", ""),
                        "Prompt": qa.get("Question", qa.get("Prompt", "")),
                        "_waveform_path": waveform_key,  # Store original waveform for matching
                        "_category": qa.get("Category", "")  # Store category for judge selection
                    }
            print(f"Auto-flattened nested JSON: {len(data)} waveforms -> {len(result)} Q&A pairs")
            return result
        else:
            # Convert to expected format
            result = {}
            for key, value in data.items():
                if isinstance(value, dict):
                    result[key] = {
                        "Generation": value.get(generation_key, value.get("Generation", "")),
                        "Ground truth": value.get("Ground truth", ""),
                        "Prompt": value.get("Question", value.get("Prompt", ""))
                    }
                else:
                    result[key] = {
                        "Generation": str(value),
                        "Ground truth": "",
                        "Prompt": ""
                    }
            return result
    else:
        # List format - convert to dict
        result = {}
        for i, item in enumerate(data):
            key = str(i)
            if isinstance(item, dict):
                result[key] = {
                    "Generation": item.get(generation_key, item.get("Generation", "")),
                    "Ground truth": item.get("Ground truth", ""),
                    "Prompt": item.get("Prompt", "")
                }
            else:
                result[key] = {
                    "Generation": str(item),
                    "Ground truth": "",
                    "Prompt": ""
                }
        return result

def load_parquet_metadata(parquet_path: str) -> pd.DataFrame:
    """Load parquet file with pandas and pyarrow."""
    df = pd.read_parquet(parquet_path, engine='pyarrow')

    # Handle different column names for waveform path
    waveform_col = None
    for col in ["Waveform_psapath", "waveform_path_psa", "waveform_path"]:
        if col in df.columns:
            waveform_col = col
            break

    if waveform_col is None:
        print("Warning: No waveform path column found")
        df["Waveform_psapath"] = "unknown_waveform"
    else:
        df["Waveform_psapath"] = df[waveform_col]

    if "prompt_category" not in df.columns:
        print("Warning: prompt_category column not found")
        df["prompt_category"] = "unknown_category"

    return df

def extract_npy_basename(filepath: str) -> str:
    """Extract .npy basename from filepath."""
    if not filepath:
        return ""

    # Get basename and keep .npy extension for matching
    basename = os.path.basename(filepath)
    return basename

def normalize_filename(filename: str) -> str:
    """Normalize filename for case-insensitive matching."""
    return filename.lower().strip()

def merge_generations_with_metadata(
    generations: Dict[str, Any],
    metadata_df: pd.DataFrame,
    json_key_field: str = "Generation",
    gt_key_field: str = "Ground truth",
    prompt_key_field: str = "Prompt"
) -> List[Dict[str, Any]]:
    """
    Merge generations JSON with parquet metadata on .npy basename.

    IMPORTANT: This function now uses category-aware matching to prevent
    mismatches where e.g., json_interpretation samples get matched to LVEF
    parquet rows for the same waveform.

    Args:
        generations: Loaded generations JSON
        metadata_df: Loaded parquet DataFrame
        json_key_field: Key for generation in JSON
        gt_key_field: Key for ground truth in JSON
        prompt_key_field: Key for prompt in JSON

    Returns:
        List of merged records
    """
    merged_records = []
    unmatched_json_keys = []

    # Create TWO mappings:
    # 1. (basename, category) -> row for category-specific matching
    # 2. basename -> row for fallback matching (uses first row found)
    metadata_map_with_category = {}  # Key: (normalized_basename, category)
    metadata_map_basename_only = {}  # Key: normalized_basename (fallback)

    for idx, row in metadata_df.iterrows():
        # Try different possible column names for waveform path
        waveform_path = row.get('Waveform_psapath', '') or row.get('waveform_path_psa', '') or row.get('waveform_path', '')
        if waveform_path:
            npy_basename = extract_npy_basename(waveform_path)
            normalized_name = normalize_filename(npy_basename)
            category = row.get('prompt_category', 'unknown')

            # Store with category key for precise matching
            metadata_map_with_category[(normalized_name, category)] = row.to_dict()

            # Store basename-only for fallback (only store first occurrence)
            if normalized_name not in metadata_map_basename_only:
                metadata_map_basename_only[normalized_name] = row.to_dict()

    # Process each generation
    for json_key, json_data in generations.items():
        # Skip special keys that don't represent actual generations
        if json_key.startswith('__') or not isinstance(json_data, dict):
            continue

        # Check if we have a stored waveform path from checkpoint format
        stored_waveform_path = json_data.get('_waveform_path', '')
        if stored_waveform_path:
            # Use the stored waveform path for matching
            json_basename = normalize_filename(os.path.basename(stored_waveform_path))
        else:
            # Extract basename from JSON key
            json_basename = normalize_filename(json_key)

        # CRITICAL: Infer category from the question text
        # This prevents json_interpretation samples from being matched to LVEF rows
        question_text = json_data.get(prompt_key_field, '') or json_data.get('Question', '')
        inferred_category = infer_category_from_question(question_text)

        # Store JSON category (prefer stored, then inferred)
        json_category = json_data.get('_category', '') or inferred_category

        # Try category-aware match first (most precise)
        metadata_row = metadata_map_with_category.get((json_basename, json_category))

        # If no category match, try with inferred category
        if metadata_row is None and inferred_category != json_category:
            metadata_row = metadata_map_with_category.get((json_basename, inferred_category))

        # If still no match, try basename-only fallback
        if metadata_row is None:
            metadata_row = metadata_map_basename_only.get(json_basename)

        # If no exact match, try numeric ID matching (fallback)
        if metadata_row is None:
            # Extract numeric ID from JSON key (e.g., '0288885_06-13-2012_14-47-25.npy' -> '0288885')
            json_match = re.search(r'(\d+)', json_key)
            if json_match:
                json_id = json_match.group(1)

                # Look for matching numeric ID in parquet paths
                for normalized_name, row_data in metadata_map_basename_only.items():
                    parquet_match = re.search(r'(\d+)', normalized_name)
                    if parquet_match and parquet_match.group(1) == json_id:
                        metadata_row = row_data
                        break

        # If still no match, try stem matching (remove common suffixes)
        if metadata_row is None:
            json_stem = json_basename
            # Remove common suffixes
            for suffix in ['_epoch', '_val', '_test', '_train']:
                if json_stem.endswith(suffix):
                    json_stem = json_stem[:-len(suffix)]
                    break

            # Try stem match
            for normalized_name, row_data in metadata_map_basename_only.items():
                if normalized_name.startswith(json_stem) or json_stem.startswith(normalized_name):
                    metadata_row = row_data
                    break

        # Create merged record
        merged_record = {
            'json_key': json_key,
            'generation': json_data.get(json_key_field, ''),
            'ground_truth': json_data.get(gt_key_field, ''),
            'prompt': json_data.get(prompt_key_field, ''),
            'matched': metadata_row is not None,
            'json_category': json_category,  # Preserve JSON category for judge selection
            'inferred_category': inferred_category  # Store inferred category for debugging
        }

        # Add metadata if matched
        if metadata_row:
            # Preserve original values from JSON before update
            original_generation = merged_record['generation']
            original_ground_truth = merged_record['ground_truth']
            original_prompt = merged_record['prompt']

            merged_record.update(metadata_row)

            # Restore original values from JSON (they should not be overwritten by parquet)
            if original_generation:
                merged_record['generation'] = original_generation
            if original_ground_truth:
                merged_record['ground_truth'] = original_ground_truth
            if original_prompt:
                merged_record['prompt'] = original_prompt

            # CRITICAL: Use inferred category for judge selection, NOT parquet category
            # This ensures json_interpretation samples use json_interpretation_judge
            # even if they matched against an LVEF parquet row
            if inferred_category and inferred_category != 'unknown':
                merged_record['prompt_category'] = inferred_category
            elif json_category and json_category != 'unknown':
                merged_record['prompt_category'] = json_category
            # else: keep parquet's prompt_category as fallback
        else:
            # Track unmatched records
            unmatched_json_keys.append(json_key)
            # Add empty metadata fields, use inferred category
            merged_record.update({
                'Waveform_psapath': '',
                'prompt_category': inferred_category if inferred_category != 'unknown' else 'unknown'
            })

        merged_records.append(merged_record)

    # Print diagnostic info if there are unmatched records
    if unmatched_json_keys:
        print("\n" + "="*80)
        print(f"⚠️  MATCHING DIAGNOSTICS: {len(unmatched_json_keys)} unmatched records")
        print("="*80)

        # Show sample of unmatched JSON keys (first 5)
        print("\n📋 Sample unmatched JSON keys (first 5):")
        for i, key in enumerate(unmatched_json_keys[:5], 1):
            print(f"  {i}. {key}")

        # Show sample of available parquet basenames (first 5)
        print("\n📋 Sample available parquet basenames (first 5):")
        for i, basename in enumerate(list(metadata_map_basename_only.keys())[:5], 1):
            print(f"  {i}. {basename}")

        # Show some statistics
        print(f"\n📊 Statistics:")
        print(f"  - Total JSON keys: {len(generations)}")
        print(f"  - Total parquet basenames: {len(metadata_map_basename_only)}")
        print(f"  - Matched records: {len(generations) - len(unmatched_json_keys)}")
        print(f"  - Unmatched records: {len(unmatched_json_keys)}")
        print(f"  - Match rate: {(len(generations) - len(unmatched_json_keys)) / len(generations) * 100:.1f}%")

        # Show pattern analysis
        print("\n🔍 Pattern Analysis:")

        # Analyze JSON key patterns
        json_has_extension = sum(1 for k in list(unmatched_json_keys[:10]) if '.npy' in k.lower())
        json_has_timestamp = sum(1 for k in list(unmatched_json_keys[:10]) if any(c.isdigit() for c in k))

        print(f"  JSON keys (sample of 10):")
        print(f"    - Have .npy extension: {json_has_extension}/10")
        print(f"    - Have timestamps/numbers: {json_has_timestamp}/10")

        # Analyze parquet basename patterns
        parquet_keys = list(metadata_map_basename_only.keys())[:10]
        parquet_has_extension = sum(1 for k in parquet_keys if '.npy' in k.lower())
        parquet_has_timestamp = sum(1 for k in parquet_keys if any(c.isdigit() for c in k))

        print(f"  Parquet basenames (sample of 10):")
        print(f"    - Have .npy extension: {parquet_has_extension}/10")
        print(f"    - Have timestamps/numbers: {parquet_has_timestamp}/10")

        print("\n" + "="*80 + "\n")

    return merged_records

def sample_records(
    records: List[Dict[str, Any]],
    sample_size: Optional[int] = None,
    stratify_by: Optional[str] = None,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """
    Sample records with optional stratification.

    Args:
        records: List of merged records
        sample_size: Number of records to sample (None for all)
        stratify_by: Field to stratify by (e.g., 'prompt_category')
        seed: Random seed for reproducibility

    Returns:
        Sampled records
    """
    if sample_size is None or sample_size >= len(records):
        return records

    import random
    random.seed(seed)

    if stratify_by is None:
        # Random sampling
        return random.sample(records, sample_size)

    # Stratified sampling
    # Group by stratification field
    groups = {}
    for record in records:
        category = record.get(stratify_by, 'unknown')
        if category not in groups:
            groups[category] = []
        groups[category].append(record)

    # Sample from each group proportionally
    sampled_records = []
    total_records = len(records)

    for category, group_records in groups.items():
        group_size = len(group_records)
        group_sample_size = max(1, int(sample_size * group_size / total_records))

        if group_sample_size >= group_size:
            sampled_records.extend(group_records)
        else:
            sampled_records.extend(random.sample(group_records, group_sample_size))

    # If we need more records, randomly sample additional ones
    if len(sampled_records) < sample_size:
        remaining_records = [r for r in records if r not in sampled_records]
        additional_needed = sample_size - len(sampled_records)
        if remaining_records:
            additional_records = random.sample(remaining_records, min(additional_needed, len(remaining_records)))
            sampled_records.extend(additional_records)

    # If we have too many, randomly remove some
    if len(sampled_records) > sample_size:
        sampled_records = random.sample(sampled_records, sample_size)

    return sampled_records

def get_category_judge_mapping() -> Dict[str, List[str]]:
    """
    Get mapping from prompt_category to list of judge names.

    Returns:
        Dictionary mapping categories to judge lists
    """
    return {
        "json_interpretation": ["json_interpretation_judge"],
        "interpretation_complex": ["interpretation_judge"],
        "interpretation": ["interpretation_judge"],  # Add simple interpretation category
        "ecg_interval": ["ecg_interval_judge"],
        "lvef": ["lvef_judge"],
        "classification": ["classification_judge"],
        "acs_severity": ["classification_judge"],
        "culprit_artery": ["classification_judge"],
        "afib_risk": ["classification_judge"],
        "urgency_assessment": ["classification_judge"],
        "localization_st_elevation": ["classification_judge"],  # Placeholder
        "localization_st_depression": ["classification_judge"],  # Placeholder
        "localization_q_wave": ["classification_judge"],  # Placeholder
        "localization_t_wave": ["classification_judge"],  # Placeholder
        "localization_qrs_axis": ["classification_judge"],  # Placeholder
        "category_rhythm": ["classification_judge"],  # Placeholder
        "category_infarct_ischemia": ["classification_judge"],  # Placeholder
        "category_conduction": ["classification_judge"],  # Placeholder
        "category_chamber": ["classification_judge"],  # Placeholder
        "category_pericarditis": ["classification_judge"],  # Placeholder
        "category_other": ["classification_judge"]  # Placeholder
    }
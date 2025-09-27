"""
Utilities for merging generation JSON with parquet metadata.
Handles merging on .npy basename against Waveform_psapath.
"""

import os
import json
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path

def load_generations_json(json_path: str) -> Dict[str, Any]:
    """Load generations JSON file and normalize structure."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Handle different JSON structures
    if isinstance(data, dict):
        # Check if it's already in the expected format
        first_key = next(iter(data.keys()))
        if isinstance(data[first_key], dict) and "Generation" in data[first_key]:
            # Already in expected format
            return data
        else:
            # Convert to expected format
            result = {}
            for key, value in data.items():
                if isinstance(value, dict):
                    result[key] = {
                        "Generation": value.get("Generation", ""),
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
                    "Generation": item.get("Generation", ""),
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

    # Create mapping from normalized basename to metadata row
    metadata_map = {}
    for idx, row in metadata_df.iterrows():
        # Try different possible column names for waveform path
        waveform_path = row.get('Waveform_psapath', '') or row.get('waveform_path_psa', '') or row.get('waveform_path', '')
        if waveform_path:
            npy_basename = extract_npy_basename(waveform_path)
            normalized_name = normalize_filename(npy_basename)
            metadata_map[normalized_name] = row.to_dict()

    # Process each generation
    for json_key, json_data in generations.items():
        # Extract basename from JSON key
        json_basename = normalize_filename(json_key)

        # Try exact match first
        metadata_row = metadata_map.get(json_basename)

        # If no exact match, try numeric ID matching
        if metadata_row is None:
            import re
            # Extract numeric ID from JSON key (e.g., '0288885_06-13-2012_14-47-25.npy' -> '0288885')
            json_match = re.search(r'(\d+)', json_key)
            if json_match:
                json_id = json_match.group(1)

                # Look for matching numeric ID in parquet paths
                for normalized_name, row_data in metadata_map.items():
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
            for normalized_name, row_data in metadata_map.items():
                if normalized_name.startswith(json_stem) or json_stem.startswith(normalized_name):
                    metadata_row = row_data
                    break

        # Create merged record
        merged_record = {
            'json_key': json_key,
            'generation': json_data.get(json_key_field, ''),
            'ground_truth': json_data.get(gt_key_field, ''),
            'prompt': json_data.get(prompt_key_field, ''),
            'matched': metadata_row is not None
        }

        # Add metadata if matched
        if metadata_row:
            merged_record.update(metadata_row)
        else:
            # Add empty metadata fields
            merged_record.update({
                'Waveform_psapath': '',
                'prompt_category': 'unknown'
            })

        merged_records.append(merged_record)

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
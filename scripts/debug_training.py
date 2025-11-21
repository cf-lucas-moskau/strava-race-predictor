#!/usr/bin/env python3
"""Debug script to investigate data leakage in model training."""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_transformer import load_processed_data
from src.feature_engineer import engineer_all_features


def debug_training_data():
    """Investigate potential data leakage issues."""

    print("=" * 80)
    print("DEBUGGING TRAINING DATA")
    print("=" * 80)

    # Load processed data
    print("\n1. Loading processed data...")
    dataframes = load_processed_data()
    activities_df = dataframes.get("activities")
    intervals_df = dataframes.get("intervals")
    hr_zones_df = dataframes.get("hr_zones")

    if activities_df is None or activities_df.empty:
        print("ERROR: No activities data available")
        return

    print(f"   Total activities: {len(activities_df)}")

    # Check race identification
    print("\n2. Checking race identification...")
    if "is_race" in activities_df.columns:
        num_races = activities_df["is_race"].sum()
        num_non_races = (~activities_df["is_race"]).sum()
        print(f"   Races: {num_races}")
        print(f"   Non-races: {num_non_races}")

        # Show race types
        if "race_type" in activities_df.columns:
            race_types = activities_df[activities_df["is_race"]][
                "race_type"
            ].value_counts()
            print(f"   Race types:\n{race_types}")
    else:
        print("   WARNING: 'is_race' column not found!")

    # Engineer features
    print("\n3. Engineering features...")
    features_df = engineer_all_features(activities_df, intervals_df, hr_zones_df)
    print(f"   Total features: {len(features_df.columns)}")
    print(f"   Total rows: {len(features_df)}")

    # Check target variables
    print("\n4. Checking target variables...")
    target_cols = ["best_10k_time", "best_half_marathon_time", "best_marathon_time"]
    for target_col in target_cols:
        if target_col in features_df.columns:
            non_null = features_df[target_col].notna().sum()
            print(f"   {target_col}: {non_null} non-null values")
            if non_null > 0:
                print(
                    f"      Range: {features_df[target_col].min():.0f}s - {features_df[target_col].max():.0f}s"
                )
                print(
                    f"      Mean: {features_df[target_col].mean():.0f}s ({features_df[target_col].mean()/60:.1f} min)"
                )

    # Check for 10K specifically
    print("\n5. Detailed analysis for 10K prediction...")
    target_col = "best_10k_time"

    if target_col not in features_df.columns:
        print(f"   ERROR: {target_col} not found in features")
        return

    # Get non-race activities with target values
    non_race_mask = ~features_df.get("is_race", pd.Series([False] * len(features_df)))
    valid_mask = features_df[target_col].notna() & non_race_mask

    print(f"   Non-race activities: {non_race_mask.sum()}")
    print(f"   With target values: {valid_mask.sum()}")

    if valid_mask.sum() == 0:
        print("   ERROR: No valid training data!")
        print("\n   This means no non-race activities have target values.")
        print("   This could happen if:")
        print("   - Target values are only set on race activities themselves")
        print(
            "   - Target values are not being forward/backward filled to training activities"
        )
        return

    # Get sample of training data
    train_sample = features_df[valid_mask].head(10)

    print(f"\n6. Sample of training data (first 10 non-race activities with targets):")
    cols_to_show = ["name", "distance", "moving_time", "is_race", target_col]
    cols_to_show = [c for c in cols_to_show if c in train_sample.columns]
    print(train_sample[cols_to_show].to_string())

    # Check for perfect correlations
    print(f"\n7. Checking for features with perfect correlation to target...")

    # Exclude metadata/target columns
    exclude_cols = [
        "activity_id",
        "name",
        "type",
        "start_date",
        "start_date_local",
        "timezone",
        "start_date_dt",
        "best_10k_time",
        "best_half_marathon_time",
        "best_marathon_time",
        "is_race",
        "race_type",
        "confidence",
        "reasons",
        "gear_id",
        "has_kudoed",
    ]

    X = features_df.loc[valid_mask].copy()
    y = features_df.loc[valid_mask, target_col].copy()

    # Filter to numeric columns only
    feature_cols = [col for col in X.columns if col not in exclude_cols]
    X = X[feature_cols].select_dtypes(include=[np.number])

    # Calculate correlations
    correlations = X.corrwith(y).abs().sort_values(ascending=False)

    print(f"\n   Top 20 features by absolute correlation with {target_col}:")
    print(correlations.head(20).to_string())

    # Flag suspiciously high correlations
    high_corr = correlations[correlations > 0.95]
    if len(high_corr) > 0:
        print(
            f"\n   ⚠️  WARNING: {len(high_corr)} features with >0.95 correlation (likely leakage):"
        )
        for feat, corr in high_corr.items():
            print(f"      {feat}: {corr:.4f}")
            # Show some sample values
            print(f"         Sample values: {X[feat].head(5).values}")
            print(f"         Target values: {y.head(5).values}")

    # Check if any excluded features are still present
    print(f"\n8. Checking for performance features that should be excluded...")
    performance_features = [
        "elapsed_time",
        "moving_time",
        "average_speed",
        "max_speed",
        "pace_min_per_km",
        "pace_min_per_mile",
        "distance",
        "total_elevation_gain",
        "average_heartrate",
        "max_heartrate",
    ]
    found_perf_features = [f for f in performance_features if f in X.columns]
    if found_perf_features:
        print(
            f"   ⚠️  WARNING: Found {len(found_perf_features)} performance features that should be excluded:"
        )
        for feat in found_perf_features:
            print(f"      - {feat}")
    else:
        print(f"   ✓ Good: No performance features found in training data")

    # Check rolling features
    print(f"\n9. Checking rolling/training history features...")
    rolling_features = [
        col
        for col in X.columns
        if any(period in col for period in ["_7d", "_14d", "_30d", "_90d"])
    ]
    print(f"   Found {len(rolling_features)} rolling features:")
    for feat in rolling_features[:10]:
        print(f"      - {feat}")
    if len(rolling_features) > 10:
        print(f"      ... and {len(rolling_features) - 10} more")

    print("\n" + "=" * 80)
    print("DEBUGGING COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    debug_training_data()

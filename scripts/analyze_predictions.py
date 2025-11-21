#!/usr/bin/env python3
"""Analyze why models are performing poorly."""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_transformer import load_processed_data
from src.feature_engineer import engineer_all_features


def analyze_race_history():
    """Analyze race history and timing."""
    dataframes = load_processed_data()
    activities_df = dataframes.get("activities")

    if activities_df is None:
        print("No activities data")
        return

    # Filter to races
    races = activities_df[activities_df["is_race"] == True].copy()

    if races.empty:
        print("No races found")
        return

    races = races.sort_values("start_date_dt")

    print("\n" + "=" * 80)
    print("RACE HISTORY ANALYSIS")
    print("=" * 80)

    for race_type in ["10K", "Half Marathon", "Marathon"]:
        type_races = races[races["race_type"] == race_type]

        if type_races.empty:
            continue

        print(f"\n{race_type} Races ({len(type_races)} total):")
        print("-" * 60)

        for idx, race in type_races.iterrows():
            date = race["start_date_dt"]
            time_min = race["moving_time"] / 60
            pace = race.get("pace_min_per_km", 0)
            print(
                f"  {date.strftime('%Y-%m-%d')}: {time_min:.1f} min ({pace:.2f} min/km)"
            )

    # Check time distribution
    print("\n" + "=" * 80)
    print("TIME DISTRIBUTION OF TRAINING ACTIVITIES")
    print("=" * 80)

    training = activities_df[activities_df["is_race"] != True].copy()
    training = training.sort_values("start_date_dt")

    if not training.empty:
        first_date = training["start_date_dt"].min()
        last_date = training["start_date_dt"].max()
        print(
            f"\nTraining activities span: {first_date.strftime('%Y-%m-%d')} to {last_date.strftime('%Y-%m-%d')}"
        )
        print(f"Total days: {(last_date - first_date).days}")
        print(f"Total training activities: {len(training)}")

    print("\n" + "=" * 80)
    print("TARGET ASSIGNMENT ANALYSIS")
    print("=" * 80)

    # Engineer features to get target assignments
    intervals_df = dataframes.get("intervals")
    hr_zones_df = dataframes.get("hr_zones")
    features_df = engineer_all_features(activities_df, intervals_df, hr_zones_df)

    for race_type, target_col in [
        ("10K", "best_10k_time"),
        ("Half Marathon", "best_half_marathon_time"),
        ("Marathon", "best_marathon_time"),
    ]:

        with_target = features_df[
            (features_df[target_col].notna()) & (features_df["is_race"] != True)
        ].copy()

        if with_target.empty:
            continue

        print(f"\n{race_type}:")
        print(f"  Training activities with targets: {len(with_target)}")
        print(
            f"  Target value range: {with_target[target_col].min()/60:.1f} - {with_target[target_col].max()/60:.1f} min"
        )
        print(f"  Target value std: {with_target[target_col].std()/60:.1f} min")

        # Show distribution of target values
        target_counts = with_target[target_col].value_counts().head(5)
        print(f"  Most common target values:")
        for target_val, count in target_counts.items():
            print(f"    {target_val/60:.1f} min: {count} activities")


def analyze_temporal_patterns():
    """Analyze if there are strong temporal patterns."""
    dataframes = load_processed_data()
    activities_df = dataframes.get("activities")
    intervals_df = dataframes.get("intervals")
    hr_zones_df = dataframes.get("hr_zones")

    features_df = engineer_all_features(activities_df, intervals_df, hr_zones_df)

    print("\n" + "=" * 80)
    print("TEMPORAL PATTERN ANALYSIS")
    print("=" * 80)

    for race_type, target_col in [("10K", "best_10k_time")]:  # Just analyze 10K for now

        train_data = features_df[
            (features_df[target_col].notna()) & (features_df["is_race"] != True)
        ].copy()

        if len(train_data) < 10:
            continue

        print(f"\n{race_type} Analysis:")

        # Sort by date
        train_data = train_data.sort_values("days_since_activity", ascending=False)

        # Split into old and new
        split_idx = int(len(train_data) * 0.8)
        train_set = train_data.iloc[split_idx:]
        test_set = train_data.iloc[:split_idx]

        print(f"  Training set (older): {len(train_set)} samples")
        print(f"    Target mean: {train_set[target_col].mean()/60:.1f} min")
        print(f"    Target std: {train_set[target_col].std()/60:.1f} min")
        print(f"    Avg pace mean: {train_set['avg_pace_30d'].mean():.2f} min/km")

        print(f"  Test set (newer): {len(test_set)} samples")
        print(f"    Target mean: {test_set[target_col].mean()/60:.1f} min")
        print(f"    Target std: {test_set[target_col].std()/60:.1f} min")
        print(f"    Avg pace mean: {test_set['avg_pace_30d'].mean():.2f} min/km")

        # Check if there's a shift
        train_mean = train_set[target_col].mean()
        test_mean = test_set[target_col].mean()
        diff = abs(train_mean - test_mean) / 60

        if diff > 2:
            print(
                f"\n  ⚠️ WARNING: Large difference in target between train/test ({diff:.1f} min)"
            )
            print(f"  This suggests fitness changed significantly over time,")
            print(f"  making temporal split challenging.")


if __name__ == "__main__":
    analyze_race_history()
    analyze_temporal_patterns()

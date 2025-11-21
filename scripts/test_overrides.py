#!/usr/bin/env python3
"""Test script to verify race overrides are working."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.race_overrides import load_race_overrides, mark_activity_as_not_race
from src.data_transformer import load_processed_data

# Test: Load current overrides
print("=== Current Overrides ===")
overrides = load_race_overrides()
print(f"Marked as race: {len(overrides['marked_as_race'])}")
print(f"Marked as NOT race: {len(overrides['marked_as_not_race'])}")
if overrides["marked_as_not_race"]:
    print(f"NOT race IDs: {list(overrides['marked_as_not_race'])}")

# Test: Load processed activities
print("\n=== Loading Processed Activities ===")
dataframes = load_processed_data()
if dataframes and "activities" in dataframes:
    activities_df = dataframes["activities"]
    print(f"Total activities: {len(activities_df)}")
    
    # Check if activity_id column exists
    if "activity_id" in activities_df.columns:
        print(f"Activity ID column exists")
        print(f"Sample activity IDs: {activities_df['activity_id'].head(10).tolist()}")
        
        # Check race count
        race_count = activities_df["is_race"].sum()
        print(f"Total races: {race_count}")
        
        # Check if any overridden activities are present
        if overrides["marked_as_not_race"]:
            activities_df["activity_id"] = activities_df["activity_id"].astype(str)
            overridden_mask = activities_df["activity_id"].isin(overrides["marked_as_not_race"])
            overridden_count = overridden_mask.sum()
            print(f"\nActivities with 'NOT race' override present: {overridden_count}")
            
            if overridden_count > 0:
                overridden = activities_df[overridden_mask][["activity_id", "name", "is_race", "race_type", "reasons"]]
                print("Overridden activities:")
                print(overridden.to_string())
            else:
                print("⚠ Warning: Override IDs not found in activities DataFrame!")
                print(f"Looking for IDs: {list(overrides['marked_as_not_race'])[:5]}")
    else:
        print("⚠ ERROR: No activity_id column in DataFrame!")
        print(f"Available columns: {activities_df.columns.tolist()}")
else:
    print("⚠ ERROR: Could not load activities DataFrame")

print("\n=== Test Complete ===")


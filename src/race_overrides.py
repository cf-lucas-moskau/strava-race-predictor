"""Manual race tagging/overrides for improving training data quality."""

import json
from pathlib import Path
from typing import Dict, Set
import pandas as pd

from src.config import DATA_DIR

OVERRIDES_FILE = DATA_DIR / "race_overrides.json"


def load_race_overrides() -> Dict[str, Set[str]]:
    """Load manual race overrides from file.
    
    Returns:
        Dictionary with:
        - 'marked_as_race': Set of activity IDs manually marked as races
        - 'marked_as_not_race': Set of activity IDs manually unmarked as races
    """
    if not OVERRIDES_FILE.exists():
        return {
            "marked_as_race": set(),
            "marked_as_not_race": set(),
        }
    
    try:
        with open(OVERRIDES_FILE, "r") as f:
            data = json.load(f)
        
        return {
            "marked_as_race": set(data.get("marked_as_race", [])),
            "marked_as_not_race": set(data.get("marked_as_not_race", [])),
        }
    except Exception as e:
        print(f"Error loading race overrides: {e}")
        return {
            "marked_as_race": set(),
            "marked_as_not_race": set(),
        }


def save_race_overrides(overrides: Dict[str, Set[str]]) -> None:
    """Save manual race overrides to file.
    
    Args:
        overrides: Dictionary with marked_as_race and marked_as_not_race sets
    """
    # Convert sets to lists for JSON serialization
    data = {
        "marked_as_race": list(overrides["marked_as_race"]),
        "marked_as_not_race": list(overrides["marked_as_not_race"]),
    }
    
    with open(OVERRIDES_FILE, "w") as f:
        json.dump(data, f, indent=2)


def mark_activity_as_race(activity_id: str) -> None:
    """Manually mark an activity as a race.
    
    Args:
        activity_id: The activity ID to mark as a race
    """
    overrides = load_race_overrides()
    
    # Add to marked_as_race
    overrides["marked_as_race"].add(str(activity_id))
    
    # Remove from marked_as_not_race if present
    overrides["marked_as_not_race"].discard(str(activity_id))
    
    save_race_overrides(overrides)
    print(f"Marked activity {activity_id} as race")


def mark_activity_as_not_race(activity_id: str) -> None:
    """Manually mark an activity as NOT a race.
    
    Args:
        activity_id: The activity ID to mark as not a race
    """
    overrides = load_race_overrides()
    
    # Add to marked_as_not_race
    overrides["marked_as_not_race"].add(str(activity_id))
    
    # Remove from marked_as_race if present
    overrides["marked_as_race"].discard(str(activity_id))
    
    save_race_overrides(overrides)
    print(f"Marked activity {activity_id} as NOT a race")


def apply_race_overrides(activities_df: pd.DataFrame) -> pd.DataFrame:
    """Apply manual race overrides to activities DataFrame.
    
    Args:
        activities_df: DataFrame with activities (must have activity_id and is_race columns)
    
    Returns:
        DataFrame with manual overrides applied
    """
    if activities_df is None or activities_df.empty:
        return activities_df
    
    if "activity_id" not in activities_df.columns:
        print("Warning: No activity_id column, cannot apply overrides")
        return activities_df
    
    overrides = load_race_overrides()
    
    # Debug output
    print(f"\n=== Applying Race Overrides ===")
    print(f"Marked as race: {len(overrides['marked_as_race'])} activities")
    print(f"Marked as NOT race: {len(overrides['marked_as_not_race'])} activities")
    if overrides["marked_as_not_race"]:
        print(f"NOT race IDs: {list(overrides['marked_as_not_race'])[:10]}...")
    
    # Convert activity_id to string for comparison
    activities_df["activity_id"] = activities_df["activity_id"].astype(str)
    
    # Apply manual race markings
    if overrides["marked_as_race"]:
        mask = activities_df["activity_id"].isin(overrides["marked_as_race"])
        count = mask.sum()
        if count > 0:
            activities_df.loc[mask, "is_race"] = True
            print(f"✓ Applied: {count} activities marked as races")
    
    # Apply manual non-race markings
    if overrides["marked_as_not_race"]:
        mask = activities_df["activity_id"].isin(overrides["marked_as_not_race"])
        count = mask.sum()
        if count > 0:
            activities_df.loc[mask, "is_race"] = False
            # Clear race metadata for unmarked races
            activities_df.loc[mask, "race_type"] = None
            activities_df.loc[mask, "confidence"] = None
            activities_df.loc[mask, "reasons"] = "Manually marked as NOT a race"
            print(f"✓ Applied: {count} activities marked as NOT races")
            # Show which ones were changed
            changed_names = activities_df.loc[mask, "name"].head(5).tolist()
            print(f"  Examples: {changed_names}")
        else:
            print(f"⚠ Warning: {len(overrides['marked_as_not_race'])} IDs in overrides but 0 matches found")
            # Debug: show some activity IDs
            sample_ids = activities_df["activity_id"].head(5).tolist()
            print(f"  Sample activity IDs in DataFrame: {sample_ids}")
    
    print(f"=== Overrides Complete ===\n")
    return activities_df


def get_override_status(activity_id: str) -> str:
    """Get the manual override status for an activity.
    
    Args:
        activity_id: The activity ID to check
    
    Returns:
        "race" if manually marked as race
        "not_race" if manually marked as not race
        "none" if no manual override
    """
    overrides = load_race_overrides()
    activity_id = str(activity_id)
    
    if activity_id in overrides["marked_as_race"]:
        return "race"
    elif activity_id in overrides["marked_as_not_race"]:
        return "not_race"
    else:
        return "none"


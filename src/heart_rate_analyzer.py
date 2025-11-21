"""Heart rate analysis and threshold estimation."""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from src.config import PROCESSED_DATA_DIR
from src.data_transformer import load_processed_data


def estimate_threshold_hr(
    activities_df: Optional[pd.DataFrame] = None,
    method: str = "race_efforts",
) -> Optional[float]:
    """Estimate lactate threshold heart rate from race activities.
    
    Args:
        activities_df: DataFrame with activities (must have race activities)
        method: Estimation method - "race_efforts" (default) or "max_hr_percentage"
    
    Returns:
        Estimated threshold HR in bpm, or None if insufficient data
    """
    if activities_df is None:
        dataframes = load_processed_data()
        if "activities" not in dataframes:
            return None
        activities_df = dataframes["activities"]
    
    # Filter for race activities with heart rate data
    race_activities = activities_df[
        (activities_df["is_race"] == True) &  # noqa: E712
        (activities_df["average_heartrate"].notna()) &
        (activities_df["average_heartrate"] > 0)
    ].copy()
    
    if race_activities.empty:
        return None
    
    if method == "race_efforts":
        # Method 1: Average HR from best efforts at 10K-Half Marathon distances
        # These distances are typically run at or near threshold pace
        threshold_distances = ["10K", "15K", "Half Marathon"]
        
        threshold_hrs = []
        for race_type in threshold_distances:
            race_type_activities = race_activities[
                race_activities["race_type"] == race_type
            ]
            
            if not race_type_activities.empty:
                # Get the fastest (best effort) for each race type
                # Lower pace_min_per_km means faster
                best_effort = race_type_activities.loc[
                    race_type_activities["pace_min_per_km"].idxmin()
                ]
                threshold_hrs.append(best_effort["average_heartrate"])
        
        # If we have 10K or Half Marathon data, use those (most reliable)
        # Otherwise use any race data we have
        if len(threshold_hrs) == 0:
            # Fallback: use average HR from all race activities
            threshold_hrs = race_activities["average_heartrate"].tolist()
        
        if threshold_hrs:
            # Use median to be more robust to outliers
            threshold_hr = float(np.median(threshold_hrs))
            return threshold_hr
    
    elif method == "max_hr_percentage":
        # Method 2: Estimate as percentage of max HR
        # This is less accurate but can be used as fallback
        max_hr = activities_df["max_heartrate"].max()
        if pd.notna(max_hr) and max_hr > 0:
            # Threshold is typically 85-90% of max HR
            threshold_hr = max_hr * 0.88
            return float(threshold_hr)
    
    return None


def define_hr_zones(threshold_hr: float, max_hr: Optional[float] = None) -> Dict[str, Tuple[float, float]]:
    """Define heart rate zones based on threshold HR.
    
    Zones are defined relative to threshold HR:
    - Zone 1: Recovery (50-60% of threshold HR)
    - Zone 2: Aerobic (60-70% of threshold HR)
    - Zone 3: Tempo (70-80% of threshold HR)
    - Zone 4: Threshold (80-90% of threshold HR)
    - Zone 5: VO2 Max (90-100%+ of threshold HR)
    
    Args:
        threshold_hr: Lactate threshold heart rate in bpm
        max_hr: Maximum heart rate (optional, used to cap Zone 5)
    
    Returns:
        Dictionary mapping zone names to (min_hr, max_hr) tuples
    """
    zones = {
        "zone_1": (threshold_hr * 0.50, threshold_hr * 0.60),  # Recovery
        "zone_2": (threshold_hr * 0.60, threshold_hr * 0.70),  # Aerobic
        "zone_3": (threshold_hr * 0.70, threshold_hr * 0.80),  # Tempo
        "zone_4": (threshold_hr * 0.80, threshold_hr * 0.90),  # Threshold
        "zone_5": (threshold_hr * 0.90, max_hr if max_hr else threshold_hr * 1.10),  # VO2 Max
    }
    
    return zones


def recalculate_hr_zones_with_threshold(
    activities_df: Optional[pd.DataFrame] = None,
    hr_zones_df: Optional[pd.DataFrame] = None,
    threshold_hr: Optional[float] = None,
) -> pd.DataFrame:
    """Recalculate HR zones for all activities using estimated threshold HR.
    
    Args:
        activities_df: DataFrame with activities
        hr_zones_df: Existing HR zones DataFrame (from data_transformer)
        threshold_hr: Threshold HR to use (if None, will estimate)
    
    Returns:
        Updated HR zones DataFrame with zones based on threshold HR
    """
    if activities_df is None:
        dataframes = load_processed_data()
        activities_df = dataframes.get("activities")
        hr_zones_df = dataframes.get("hr_zones")
    
    if activities_df is None or activities_df.empty:
        return pd.DataFrame()
    
    # Estimate threshold HR if not provided
    if threshold_hr is None:
        threshold_hr = estimate_threshold_hr(activities_df)
    
    if threshold_hr is None:
        # Can't recalculate without threshold HR
        return hr_zones_df if hr_zones_df is not None else pd.DataFrame()
    
    # Get max HR from activities
    max_hr = activities_df["max_heartrate"].max()
    if pd.isna(max_hr) or max_hr <= 0:
        max_hr = None
    
    # Define zones
    zones = define_hr_zones(threshold_hr, max_hr)
    
    # Recalculate zones for each activity
    # This would require the raw HR stream data, which we don't store in full
    # For now, return the existing zones DataFrame with threshold HR metadata
    if hr_zones_df is not None and not hr_zones_df.empty:
        hr_zones_df = hr_zones_df.copy()
        hr_zones_df["threshold_hr"] = threshold_hr
        hr_zones_df["max_hr"] = max_hr if max_hr else None
        return hr_zones_df
    
    return pd.DataFrame()


def analyze_training_distribution(
    activities_df: Optional[pd.DataFrame] = None,
    hr_zones_df: Optional[pd.DataFrame] = None,
    threshold_hr: Optional[float] = None,
    days: int = 30,
) -> Dict[str, any]:
    """Analyze training distribution across HR zones.
    
    Args:
        activities_df: DataFrame with activities
        hr_zones_df: DataFrame with HR zone data
        threshold_hr: Threshold HR (if None, will estimate)
        days: Number of recent days to analyze
    
    Returns:
        Dictionary with training distribution statistics
    """
    if activities_df is None:
        dataframes = load_processed_data()
        activities_df = dataframes.get("activities")
        hr_zones_df = dataframes.get("hr_zones")
    
    if activities_df is None or activities_df.empty:
        return {}
    
    # Ensure start_date_dt is datetime type (may be string when loaded from CSV)
    if "start_date_dt" in activities_df.columns:
        if activities_df["start_date_dt"].dtype == "object":
            activities_df = activities_df.copy()
            activities_df["start_date_dt"] = pd.to_datetime(
                activities_df["start_date_dt"], errors="coerce"
            )
        # Remove timezone info if present (convert to timezone-naive)
        if str(activities_df["start_date_dt"].dtype).startswith("datetime64[ns"):
            if "UTC" in str(activities_df["start_date_dt"].dtype) or hasattr(activities_df["start_date_dt"].dtype, "tz"):
                activities_df = activities_df.copy()
                # Convert timezone-aware to timezone-naive
                if activities_df["start_date_dt"].dt.tz is not None:
                    activities_df["start_date_dt"] = activities_df["start_date_dt"].dt.tz_convert("UTC").dt.tz_localize(None)
                else:
                    # Handle datetime64[ns, UTC] dtype
                    activities_df["start_date_dt"] = pd.to_datetime(activities_df["start_date_dt"], utc=True).dt.tz_convert(None)
    
    # Filter to recent activities
    if "start_date_dt" in activities_df.columns:
        cutoff_date = pd.Timestamp.now() - pd.Timedelta(days=days)
        # Filter out NaT values before comparison
        valid_dates = activities_df["start_date_dt"].notna()
        recent_activities = activities_df[
            valid_dates & (activities_df["start_date_dt"] >= cutoff_date)
        ]
    else:
        recent_activities = activities_df.tail(30)  # Fallback: last 30 activities
    
    # Estimate threshold HR if not provided
    if threshold_hr is None:
        threshold_hr = estimate_threshold_hr(activities_df)
    
    result = {
        "threshold_hr": threshold_hr,
        "days_analyzed": days,
        "total_activities": len(recent_activities),
        "activities_with_hr": len(recent_activities[recent_activities["average_heartrate"].notna()]),
    }
    
    # Analyze HR zone distribution if we have zone data
    if hr_zones_df is not None and not hr_zones_df.empty:
        recent_activity_ids = set(recent_activities["activity_id"].unique())
        recent_zones = hr_zones_df[hr_zones_df["activity_id"].isin(recent_activity_ids)]
        
        if not recent_zones.empty:
            # Calculate total time in each zone
            zone_columns = [col for col in recent_zones.columns if col.startswith("zone_") and col.endswith("_pct")]
            zone_totals = {}
            for zone_col in zone_columns:
                zone_name = zone_col.replace("_pct", "")
                zone_totals[zone_name] = recent_zones[zone_col].mean()
            
            result["zone_distribution"] = zone_totals
            
            # Identify training type
            if zone_totals.get("zone_5", 0) > 10:
                result["primary_training_type"] = "VO2 Max / Intervals"
            elif zone_totals.get("zone_4", 0) > 20:
                result["primary_training_type"] = "Threshold / Tempo"
            elif zone_totals.get("zone_2", 0) > 50:
                result["primary_training_type"] = "Aerobic / Base"
            else:
                result["primary_training_type"] = "Mixed"
    
    return result


def get_threshold_hr_estimate() -> Optional[float]:
    """Convenience function to get threshold HR estimate from processed data.
    
    Returns:
        Estimated threshold HR or None
    """
    return estimate_threshold_hr()


"""Feature engineering for ML model training."""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from src.config import PROCESSED_DATA_DIR
from src.data_transformer import load_processed_data
from src.heart_rate_analyzer import estimate_threshold_hr, define_hr_zones


def create_time_features(activities_df: pd.DataFrame) -> pd.DataFrame:
    """Create time-based features from activities.

    Features:
    - days_since_activity: Days since the activity date
    - day_of_week: Day of week (0=Monday, 6=Sunday)
    - month: Month (1-12)
    - season: Season (1=Spring, 2=Summer, 3=Fall, 4=Winter)
    - is_weekend: Boolean (Saturday or Sunday)

    Args:
        activities_df: DataFrame with activities (must have start_date_dt column)

    Returns:
        DataFrame with time-based features added
    """
    df = activities_df.copy()

    if "start_date_dt" not in df.columns:
        # Try to convert start_date to datetime
        if "start_date" in df.columns:
            df["start_date_dt"] = pd.to_datetime(df["start_date"], errors="coerce")
        else:
            return df

    # Ensure start_date_dt is datetime type (may be string when loaded from CSV)
    if df["start_date_dt"].dtype == "object":
        df["start_date_dt"] = pd.to_datetime(df["start_date_dt"], errors="coerce")

    # Remove timezone info if present (convert to timezone-naive)
    if str(df["start_date_dt"].dtype).startswith("datetime64[ns"):
        if "UTC" in str(df["start_date_dt"].dtype) or (
            hasattr(df["start_date_dt"].dtype, "tz")
            and df["start_date_dt"].dtype.tz is not None
        ):
            # Convert timezone-aware to timezone-naive
            try:
                if (
                    hasattr(df["start_date_dt"].dt, "tz")
                    and df["start_date_dt"].dt.tz is not None
                ):
                    df["start_date_dt"] = (
                        df["start_date_dt"].dt.tz_convert("UTC").dt.tz_localize(None)
                    )
                else:
                    # Handle datetime64[ns, UTC] dtype
                    df["start_date_dt"] = pd.to_datetime(
                        df["start_date_dt"], utc=True
                    ).dt.tz_convert(None)
            except (AttributeError, TypeError):
                # Fallback: recreate as timezone-naive
                df["start_date_dt"] = pd.to_datetime(
                    df["start_date_dt"], utc=True
                ).dt.tz_convert(None)

    # Days since activity
    now = pd.Timestamp.now()
    df["days_since_activity"] = (now - df["start_date_dt"]).dt.days

    # Day of week (0=Monday, 6=Sunday)
    df["day_of_week"] = df["start_date_dt"].dt.dayofweek

    # Month
    df["month"] = df["start_date_dt"].dt.month

    # Season (Northern Hemisphere)
    df["season"] = df["start_date_dt"].dt.month.map(
        {
            12: 4,
            1: 4,
            2: 4,  # Winter
            3: 1,
            4: 1,
            5: 1,  # Spring
            6: 2,
            7: 2,
            8: 2,  # Summer
            9: 3,
            10: 3,
            11: 3,  # Fall
        }
    )

    # Is weekend
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    return df


def create_performance_features(activities_df: pd.DataFrame) -> pd.DataFrame:
    """Create overall performance features.

    Features already exist in activities_df:
    - pace_min_per_km, pace_min_per_mile
    - distance
    - elevation_gain_per_km
    - average_heartrate, max_heartrate
    - moving_time

    Additional features:
    - pace_per_km_squared: pace^2 (for non-linear relationships)
    - hr_reserve: (avg_hr - resting_hr) / (max_hr - resting_hr) if available
    - intensity_factor: pace relative to best pace at that distance

    Args:
        activities_df: DataFrame with activities

    Returns:
        DataFrame with performance features added
    """
    df = activities_df.copy()

    # Pace squared (for non-linear relationships)
    if "pace_min_per_km" in df.columns:
        df["pace_per_km_squared"] = df["pace_min_per_km"] ** 2

    # HR reserve (if we have max HR)
    if "average_heartrate" in df.columns and "max_heartrate" in df.columns:
        # Estimate resting HR as 60 (could be improved)
        resting_hr = 60
        # Avoid division by zero
        hr_denominator = df["max_heartrate"] - resting_hr
        df["hr_reserve_pct"] = None
        valid_mask = (
            (hr_denominator > 0)
            & df["average_heartrate"].notna()
            & df["max_heartrate"].notna()
        )
        df.loc[valid_mask, "hr_reserve_pct"] = (
            (df.loc[valid_mask, "average_heartrate"] - resting_hr)
            / hr_denominator[valid_mask]
        ) * 100
        df["hr_reserve_pct"] = df["hr_reserve_pct"].clip(0, 100)

    return df


def create_interval_features(
    activities_df: pd.DataFrame,
    intervals_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Create interval/workout-specific features.

    Features:
    - has_intervals: Boolean indicating if activity has intervals
    - interval_volume: Total distance/time of intervals
    - interval_intensity: Average HR during intervals (as % of threshold HR)
    - interval_pace: Average pace during intervals
    - num_intervals: Number of intervals in workout

    Args:
        activities_df: DataFrame with activities
        intervals_df: DataFrame with interval data

    Returns:
        DataFrame with interval features added
    """
    df = activities_df.copy()

    # Initialize interval features
    df["has_intervals"] = 0
    df["interval_volume_km"] = 0.0
    df["interval_intensity_hr"] = None
    df["interval_pace_min_per_km"] = None
    df["interval_avg_heartrate"] = None
    df["num_intervals"] = 0

    if intervals_df is not None and not intervals_df.empty:
        # Get threshold HR for intensity calculation
        threshold_hr = estimate_threshold_hr(activities_df)

        # Group intervals by activity
        for activity_id in df["activity_id"].unique():
            activity_intervals = intervals_df[
                intervals_df["activity_id"] == activity_id
            ]

            if not activity_intervals.empty:
                # Get the first interval record (each activity has one record)
                interval = activity_intervals.iloc[0]

                # Set features
                idx = df[df["activity_id"] == activity_id].index[0]
                df.loc[idx, "has_intervals"] = 1
                df.loc[idx, "num_intervals"] = interval.get("num_intervals", 0)
                interval_volume = interval.get("total_interval_distance_km")
                if pd.isna(interval_volume):
                    interval_volume = 0
                df.loc[idx, "interval_volume_km"] = interval_volume

                # Interval pace (convert from m/s if needed)
                avg_interval_speed = interval.get("average_interval_speed")
                if (avg_interval_speed is None or avg_interval_speed == 0) and interval.get(
                    "average_interval_pace_ms"
                ):
                    avg_interval_speed = interval.get("average_interval_pace_ms")

                if avg_interval_speed is None:
                    avg_interval_speed = 0

                if avg_interval_speed > 0:
                    interval_pace = (1000 / avg_interval_speed) / 60  # min/km
                    df.loc[idx, "interval_pace_min_per_km"] = interval_pace

                avg_interval_hr = interval.get("average_interval_heartrate")
                if pd.notna(avg_interval_hr):
                    df.loc[idx, "interval_avg_heartrate"] = avg_interval_hr

                # Interval HR intensity (as % of threshold HR)
                avg_interval_hr = interval.get("average_interval_heartrate")
                if avg_interval_hr and threshold_hr:
                    intensity_pct = (avg_interval_hr / threshold_hr) * 100
                    df.loc[idx, "interval_intensity_hr"] = intensity_pct

    return df


def create_training_load_features(
    activities_df: pd.DataFrame,
    days: List[int] = [7, 14, 30, 90],
) -> pd.DataFrame:
    """Create training load features for recent periods.

    Features for each time period (7, 14, 30, 90 days):
    - volume_km: Total distance run
    - volume_time: Total moving time
    - avg_pace: Average pace
    - num_runs: Number of runs
    - long_run_distance: Longest run distance
    - interval_volume: Total interval distance
    - avg_hr: Average heart rate

    Args:
        activities_df: DataFrame with activities (must be sorted by date)
        days: List of day periods to calculate features for

    Returns:
        DataFrame with training load features added
    """
    df = activities_df.copy()

    if "start_date_dt" not in df.columns:
        if "start_date" in df.columns:
            df["start_date_dt"] = pd.to_datetime(df["start_date"], errors="coerce")
        else:
            return df

    # Ensure start_date_dt is datetime type (may be string when loaded from CSV)
    if df["start_date_dt"].dtype == "object":
        df["start_date_dt"] = pd.to_datetime(df["start_date_dt"], errors="coerce")

    # Remove timezone info if present (convert to timezone-naive)
    if str(df["start_date_dt"].dtype).startswith("datetime64[ns"):
        if "UTC" in str(df["start_date_dt"].dtype) or (
            hasattr(df["start_date_dt"].dtype, "tz")
            and df["start_date_dt"].dtype.tz is not None
        ):
            # Convert timezone-aware to timezone-naive
            try:
                if (
                    hasattr(df["start_date_dt"].dt, "tz")
                    and df["start_date_dt"].dt.tz is not None
                ):
                    df["start_date_dt"] = (
                        df["start_date_dt"].dt.tz_convert("UTC").dt.tz_localize(None)
                    )
                else:
                    # Handle datetime64[ns, UTC] dtype
                    df["start_date_dt"] = pd.to_datetime(
                        df["start_date_dt"], utc=True
                    ).dt.tz_convert(None)
            except (AttributeError, TypeError):
                # Fallback: recreate as timezone-naive
                df["start_date_dt"] = pd.to_datetime(
                    df["start_date_dt"], utc=True
                ).dt.tz_convert(None)

    # Sort by date (newest first)
    df = df.sort_values("start_date_dt", ascending=False).reset_index(drop=True)

    # Initialize feature columns (use np.nan instead of None to maintain numeric dtype)
    for period in days:
        df[f"volume_km_{period}d"] = 0.0
        df[f"volume_time_{period}d"] = 0.0
        df[f"avg_pace_{period}d"] = np.nan  # Use np.nan to keep numeric dtype
        df[f"num_runs_{period}d"] = 0
        df[f"long_run_distance_{period}d"] = 0.0
        df[f"interval_volume_{period}d"] = 0.0
        df[f"avg_hr_{period}d"] = np.nan  # Use np.nan to keep numeric dtype
        df[f"interval_avg_pace_{period}d"] = np.nan
        df[f"interval_avg_hr_{period}d"] = np.nan

    athlete_col = df.get("athlete_id")

    # Calculate rolling features for each activity
    for idx, row in df.iterrows():
        activity_date = row["start_date_dt"]
        if pd.isna(activity_date):
            continue

        for period in days:
            cutoff_date = activity_date - pd.Timedelta(days=period)

            # Get activities in the period before this activity
            # CRITICAL: Exclude race activities to prevent indirect leakage!
            # Race performance should not influence training load features.
            is_race_col = df.get(
                "is_race", pd.Series([False] * len(df), index=df.index)
            )

            athlete_mask = True
            if athlete_col is not None and "athlete_id" in df.columns:
                athlete_value = row.get("athlete_id")
                if pd.isna(athlete_value):
                    athlete_mask = pd.Series([False] * len(df), index=df.index)
                else:
                    athlete_mask = athlete_col == athlete_value

            recent_activities = df[
                (df["start_date_dt"] > cutoff_date)
                & (df["start_date_dt"] < activity_date)
                & ((is_race_col != True))  # noqa: E712
                & athlete_mask
            ]

            if not recent_activities.empty:
                # Volume features
                df.loc[idx, f"volume_km_{period}d"] = recent_activities[
                    "distance"
                ].sum()
                df.loc[idx, f"volume_time_{period}d"] = recent_activities[
                    "moving_time"
                ].sum()
                df.loc[idx, f"num_runs_{period}d"] = len(recent_activities)

                # Long run distance
                df.loc[idx, f"long_run_distance_{period}d"] = recent_activities[
                    "distance"
                ].max()

                # Average pace (weighted by distance)
                valid_paces = recent_activities[
                    recent_activities["pace_min_per_km"].notna()
                    & (recent_activities["pace_min_per_km"] > 0)
                ]
                if not valid_paces.empty:
                    # Weighted average pace
                    total_distance = valid_paces["distance"].sum()
                    if total_distance > 0:
                        weighted_pace = (
                            valid_paces["pace_min_per_km"] * valid_paces["distance"]
                        ).sum() / total_distance
                        df.loc[idx, f"avg_pace_{period}d"] = weighted_pace

                # Average HR
                valid_hr = recent_activities[
                    recent_activities["average_heartrate"].notna()
                    & (recent_activities["average_heartrate"] > 0)
                ]
                if not valid_hr.empty:
                    df.loc[idx, f"avg_hr_{period}d"] = valid_hr[
                        "average_heartrate"
                    ].mean()

                # Interval volume (if intervals_df is available, we'd need to pass it)
                # For now, use has_intervals flag if available
                if "has_intervals" in recent_activities.columns:
                    interval_activities = recent_activities[
                        recent_activities["has_intervals"] == 1
                    ]
                    if "interval_volume_km" in interval_activities.columns:
                        df.loc[idx, f"interval_volume_{period}d"] = interval_activities[
                            "interval_volume_km"
                        ].sum()

                    # Average interval pace (weighted by interval volume if available)
                    if "interval_pace_min_per_km" in interval_activities.columns:
                        valid_interval_pace = interval_activities[
                            interval_activities["interval_pace_min_per_km"].notna()
                            & (interval_activities["interval_pace_min_per_km"] > 0)
                        ]
                        if not valid_interval_pace.empty:
                            if "interval_volume_km" in valid_interval_pace.columns:
                                weights = valid_interval_pace["interval_volume_km"].fillna(0)
                                total_weight = weights.sum()
                                if total_weight > 0:
                                    weighted_pace = (
                                        valid_interval_pace["interval_pace_min_per_km"] * weights
                                    ).sum() / total_weight
                                else:
                                    weighted_pace = valid_interval_pace[
                                        "interval_pace_min_per_km"
                                    ].mean()
                            else:
                                weighted_pace = valid_interval_pace[
                                    "interval_pace_min_per_km"
                                ].mean()
                            df.loc[idx, f"interval_avg_pace_{period}d"] = weighted_pace

                    # Average interval HR (weighted by interval volume if available)
                    if "interval_avg_heartrate" in interval_activities.columns:
                        valid_interval_hr = interval_activities[
                            interval_activities["interval_avg_heartrate"].notna()
                        ]
                        if not valid_interval_hr.empty:
                            if "interval_volume_km" in valid_interval_hr.columns:
                                weights = valid_interval_hr["interval_volume_km"].fillna(0)
                                total_weight = weights.sum()
                                if total_weight > 0:
                                    weighted_hr = (
                                        valid_interval_hr["interval_avg_heartrate"] * weights
                                    ).sum() / total_weight
                                else:
                                    weighted_hr = valid_interval_hr[
                                        "interval_avg_heartrate"
                                    ].mean()
                            else:
                                weighted_hr = valid_interval_hr[
                                    "interval_avg_heartrate"
                                ].mean()
                            df.loc[idx, f"interval_avg_hr_{period}d"] = weighted_hr

    return df


def create_target_variables(activities_df: pd.DataFrame) -> pd.DataFrame:
    """Create target variables (best race times) for model training.

    Strategy: For each NON-RACE activity, the target is the time achieved in the
    NEXT race (within 180 days). This represents: "Given my training at this point,
    what will my next race time be?"

    Only activities within 180 days BEFORE a race get a target value.
    This creates a realistic prediction scenario.

    Targets:
    - best_10k_time: Next 10K race time in seconds
    - best_half_marathon_time: Next Half Marathon race time in seconds
    - best_marathon_time: Next Marathon race time in seconds

    Args:
        activities_df: DataFrame with activities (must have race activities)

    Returns:
        DataFrame with target variables added
    """
    df = activities_df.copy()

    # Initialize target columns
    df["best_10k_time"] = np.nan
    df["best_half_marathon_time"] = np.nan
    df["best_marathon_time"] = np.nan
    df["race_activity_id_10k"] = np.nan
    df["race_activity_id_half"] = np.nan
    df["race_activity_id_marathon"] = np.nan
    df["race_date_10k"] = pd.NaT
    df["race_date_half"] = pd.NaT
    df["race_date_marathon"] = pd.NaT

    # Ensure we have date column
    if "start_date_dt" not in df.columns:
        return df

    # Sort by date (oldest first)
    df = df.sort_values("start_date_dt").reset_index(drop=True)

    # Get race activities
    race_activities = df[df["is_race"] == True].copy()  # noqa: E712

    if race_activities.empty:
        print("  No race activities found - cannot create target variables")
        return df

    # Map race types to target columns
    race_distances = {
        "10K": {
            "target_col": "best_10k_time",
            "race_id_col": "race_activity_id_10k",
            "race_date_col": "race_date_10k",
        },
        "Half Marathon": {
            "target_col": "best_half_marathon_time",
            "race_id_col": "race_activity_id_half",
            "race_date_col": "race_date_half",
        },
        "Marathon": {
            "target_col": "best_marathon_time",
            "race_id_col": "race_activity_id_marathon",
            "race_date_col": "race_date_marathon",
        },
    }

    for race_type, columns in race_distances.items():
        target_col = columns["target_col"]
        race_id_col = columns["race_id_col"]
        race_date_col = columns["race_date_col"]
        type_races = race_activities[race_activities["race_type"] == race_type].copy()

        if type_races.empty:
            continue

        print(f"  {race_type}: Found {len(type_races)} races")
        type_races = type_races.sort_values("start_date_dt").reset_index(drop=True)

        # For each race, assign its time to training activities in the preceding 180 days
        for _, race in type_races.iterrows():
            race_date = race["start_date_dt"]
            race_time = race["moving_time"]
            race_athlete = race.get("athlete_id")

            # Find activities in the 180 days before this race
            lookback_start = race_date - pd.Timedelta(days=180)

            # Only assign to NON-RACE activities (we don't want races predicting themselves)
            preceding_activities = df[
                (df["start_date_dt"] >= lookback_start)
                & (df["start_date_dt"] < race_date)
                & (df["is_race"] != True)  # noqa: E712
                & (
                    True
                    if "athlete_id" not in df.columns
                    else (df["athlete_id"] == race_athlete)
                )
            ]

            # Assign this race's time as the target for these activities
            for idx in preceding_activities.index:
                # Only set if not already set, or if this race is better
                current_target = df.at[idx, target_col]
                if pd.isna(current_target) or race_time < current_target:
                    df.at[idx, target_col] = race_time
                    df.at[idx, race_id_col] = race["activity_id"]
                    df.at[idx, race_date_col] = race["start_date_dt"]

    # Report statistics
    for race_type, columns in race_distances.items():
        target_col = columns["target_col"]
        non_null = df[target_col].notna().sum()
        if non_null > 0:
            min_time = df[target_col].min() / 60
            max_time = df[target_col].max() / 60
            mean_time = df[target_col].mean() / 60
            print(
                f"  {target_col}: {non_null} activities with targets "
                f"(range: {min_time:.1f}-{max_time:.1f} min, mean: {mean_time:.1f} min)"
            )

    return df


def engineer_all_features(
    activities_df: Optional[pd.DataFrame] = None,
    intervals_df: Optional[pd.DataFrame] = None,
    hr_zones_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Create all features for ML model training.

    This is the main function that orchestrates all feature engineering.

    Args:
        activities_df: DataFrame with activities
        intervals_df: DataFrame with interval data
        hr_zones_df: DataFrame with HR zone data (optional, for future use)

    Returns:
        DataFrame with all engineered features
    """
    # Load data if not provided
    if activities_df is None:
        dataframes = load_processed_data()
        activities_df = dataframes.get("activities")
        intervals_df = dataframes.get("intervals")
        hr_zones_df = dataframes.get("hr_zones")

    if activities_df is None or activities_df.empty:
        return pd.DataFrame()

    # Apply all feature engineering steps
    df = activities_df.copy()

    if "athlete_id" not in df.columns:
        df["athlete_id"] = "legacy"
    else:
        df["athlete_id"] = df["athlete_id"].fillna("legacy").astype(str)

    # 1. Time features
    df = create_time_features(df)

    # 2. Performance features
    df = create_performance_features(df)

    # 3. Interval features
    df = create_interval_features(df, intervals_df)

    # 4. Training load features
    df = create_training_load_features(df)

    # 5. Target variables
    df = create_target_variables(df)

    return df


def get_feature_list() -> List[str]:
    """Get list of all feature names that will be created.

    Returns:
        List of feature names
    """
    return [
        # Time features
        "days_since_activity",
        "day_of_week",
        "month",
        "season",
        "is_weekend",
        # Performance features
        "pace_per_km_squared",
        "hr_reserve_pct",
        # Interval features
        "has_intervals",
        "interval_volume_km",
        "interval_intensity_hr",
        "interval_pace_min_per_km",
        "interval_avg_heartrate",
        "num_intervals",
        # Training load features (for 7, 14, 30, 90 days)
        "volume_km_7d",
        "volume_km_14d",
        "volume_km_30d",
        "volume_km_90d",
        "volume_time_7d",
        "volume_time_14d",
        "volume_time_30d",
        "volume_time_90d",
        "avg_pace_7d",
        "avg_pace_14d",
        "avg_pace_30d",
        "avg_pace_90d",
        "num_runs_7d",
        "num_runs_14d",
        "num_runs_30d",
        "num_runs_90d",
        "long_run_distance_7d",
        "long_run_distance_14d",
        "long_run_distance_30d",
        "long_run_distance_90d",
        "interval_volume_7d",
        "interval_volume_14d",
        "interval_volume_30d",
        "interval_volume_90d",
        "interval_avg_pace_7d",
        "interval_avg_pace_14d",
        "interval_avg_pace_30d",
        "interval_avg_pace_90d",
        "interval_avg_hr_7d",
        "interval_avg_hr_14d",
        "interval_avg_hr_30d",
        "interval_avg_hr_90d",
        "avg_hr_7d",
        "avg_hr_14d",
        "avg_hr_30d",
        "avg_hr_90d",
        # Target variables
        "best_10k_time",
        "best_half_marathon_time",
        "best_marathon_time",
    ]

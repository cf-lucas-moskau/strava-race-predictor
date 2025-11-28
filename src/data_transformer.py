"""Transform raw Strava activity data into structured DataFrames."""

import json
import statistics
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from src.config import (
    ACTIVITIES_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    get_athlete_activities_dir,
)

MIN_INTERVAL_LAPS = 4
MIN_FAST_LAPS = 2
MIN_SLOW_LAPS = 1
FAST_LAP_THRESHOLD = 0.9  # lap must be <= 90% of avg pace to count as fast
SLOW_LAP_THRESHOLD = 1.1  # lap must be >= 110% of avg pace to count as recovery
MAX_INTERVAL_DISTANCE_VARIATION = 0.5  # allow ±50% distance difference from median

try:
    from src.athlete_store import (
        get_athlete as get_stored_athlete,
        list_athletes as list_stored_athletes,
    )
except Exception:
    get_stored_athlete = None
    list_stored_athletes = None


def load_activity_file(
    activity_id: int,
    athlete_id: Optional[str] = None,
    activities_dir=None,
) -> Optional[Dict[str, Any]]:
    """Load a single activity JSON file."""
    candidate_paths = []

    if activities_dir is not None:
        candidate_paths.append(activities_dir / f"{activity_id}.json")

    if athlete_id:
        candidate_paths.append(
            get_athlete_activities_dir(athlete_id) / f"{activity_id}.json"
        )

    # Legacy location
    candidate_paths.append(ACTIVITIES_DIR / f"{activity_id}.json")

    # Fallback: search other athlete directories
    for subdir in RAW_DATA_DIR.iterdir():
        if not subdir.is_dir():
            continue
        candidate_paths.append(subdir / "activities" / f"{activity_id}.json")

    seen = set()
    for path in candidate_paths:
        if path in seen:
            continue
        seen.add(path)
        if path.exists():
            try:
                with open(path, "r") as f:
                    return json.load(f)
            except Exception:
                continue
    return None


def discover_activity_directories() -> List[Tuple[str, Any]]:
    """Discover athlete-specific activity directories."""
    directories: List[Tuple[str, Any]] = []

    for child in RAW_DATA_DIR.iterdir():
        if not child.is_dir() or child.name == "activities":
            continue
        activities_dir = child / "activities"
        if activities_dir.exists():
            directories.append((child.name, activities_dir))

    legacy_id = "legacy"
    if list_stored_athletes:
        try:
            athletes = list_stored_athletes(include_tokens=False)
            if len(athletes) == 1:
                candidate_id = str(athletes[0]["athlete_id"])
                existing_ids = {ath_id for ath_id, _ in directories}
                if candidate_id not in existing_ids:
                    legacy_id = candidate_id
        except Exception:
            pass

    if ACTIVITIES_DIR.exists():
        directories.append((legacy_id, ACTIVITIES_DIR))

    return directories


def get_athlete_display_name(athlete_id: str) -> Optional[str]:
    if not athlete_id or not get_stored_athlete:
        return None
    try:
        record = get_stored_athlete(athlete_id, include_tokens=False)
        if record:
            return record.get("display_name")
    except Exception:
        return None
    return None


def extract_activity_fields(
    activity_data: Dict[str, Any],
    athlete_id: Optional[str] = None,
    athlete_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract activity-level fields from raw activity data."""
    record = {
        "activity_id": activity_data.get("id"),
        "name": activity_data.get("name", ""),
        "type": activity_data.get("type"),
        "distance": activity_data.get("distance", 0) / 1000,  # Convert to km
        "moving_time": activity_data.get("moving_time", 0),
        "elapsed_time": activity_data.get("elapsed_time", 0),
        "total_elevation_gain": activity_data.get("total_elevation_gain", 0),
        "start_date": activity_data.get("start_date"),
        "start_date_local": activity_data.get("start_date_local"),
        "timezone": activity_data.get("timezone"),
        "average_speed": activity_data.get("average_speed", 0),  # m/s
        "max_speed": activity_data.get("max_speed", 0),
        "average_cadence": activity_data.get("average_cadence"),
        "average_heartrate": activity_data.get("average_heartrate"),
        "max_heartrate": activity_data.get("max_heartrate"),
        "elev_high": activity_data.get("elev_high"),
        "elev_low": activity_data.get("elev_low"),
        "suffer_score": activity_data.get("suffer_score"),
        "workout_type": activity_data.get(
            "workout_type"
        ),  # 0=None, 1=Race, 2=Long Run, 3=Workout
        "has_heartrate": activity_data.get("has_heartrate", False),
        "has_kudoed": activity_data.get("has_kudoed", False),
        "gear_id": activity_data.get("gear_id"),
        "calories": activity_data.get("calories"),
    }
    if athlete_id:
        record["athlete_id"] = athlete_id
    if athlete_name:
        record["athlete_name"] = athlete_name
    return record


def extract_lap_data(
    activity_data: Dict[str, Any], athlete_id: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Extract lap/interval data from activity."""
    laps = activity_data.get("laps", [])
    activity_id = activity_data.get("id")

    lap_records = []
    for idx, lap in enumerate(laps, 1):
        lap_records.append(
            {
                "activity_id": activity_id,
                "athlete_id": athlete_id,
                "lap_index": idx,
                "distance": lap.get("distance", 0) / 1000,  # Convert to km
                "elapsed_time": lap.get("elapsed_time", 0),
                "moving_time": lap.get("moving_time", 0),
                "average_speed": lap.get("average_speed", 0),  # m/s
                "max_speed": lap.get("max_speed", 0),
                "average_cadence": lap.get("average_cadence"),
                "average_heartrate": lap.get("average_heartrate"),
                "max_heartrate": lap.get("max_heartrate"),
                "total_elevation_gain": lap.get("total_elevation_gain", 0),
                "pace_zone": lap.get("pace_zone"),
                "split": lap.get("split"),
            }
        )

    return lap_records


def detect_interval_pattern(laps: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Detect if laps form an interval workout pattern."""
    if len(laps) < MIN_INTERVAL_LAPS:  # Need at least 2 intervals + recoveries
        return None

    # Calculate pace for each lap (convert m/s to min/km)
    lap_paces = []
    for lap in laps:
        speed_ms = lap.get("average_speed", 0)
        if speed_ms and speed_ms > 0:
            pace_min_per_km = (1000 / speed_ms) / 60  # min/km
            lap_paces.append(pace_min_per_km)
        else:
            lap_paces.append(None)

    # Simple heuristic: look for alternating fast/slow pattern
    # This is a basic implementation - can be improved
    valid_paces = [p for p in lap_paces if p is not None]
    if len(valid_paces) < MIN_INTERVAL_LAPS:
        return None

    avg_pace = sum(valid_paces) / len(valid_paces)

    # Check if there's a clear pattern of fast/slow
    fast_laps = []
    slow_laps = []

    for i, pace in enumerate(lap_paces):
        if pace is None:
            continue

        if pace < avg_pace * FAST_LAP_THRESHOLD:  # 10% faster than average
            fast_laps.append(i + 1)
        elif pace > avg_pace * SLOW_LAP_THRESHOLD:  # 10% slower than average
            slow_laps.append(i + 1)

    distance_pairs = [
        (idx, laps[idx - 1].get("distance"))
        for idx in fast_laps
        if laps[idx - 1].get("distance") is not None
        and laps[idx - 1].get("distance") > 0
    ]
    if distance_pairs:
        distances = [
            dist for _, dist in distance_pairs if dist is not None and dist > 0
        ]
        if distances:
            median_distance = statistics.median(distances)
            if median_distance and median_distance > 0:
                filtered_fast = [
                    idx
                    for idx, dist in distance_pairs
                    if dist is not None
                    and abs(dist - median_distance) / median_distance
                    <= MAX_INTERVAL_DISTANCE_VARIATION
                ]
                if len(filtered_fast) >= MIN_FAST_LAPS:
                    fast_laps = filtered_fast

    if len(fast_laps) >= MIN_FAST_LAPS and len(slow_laps) >= MIN_SLOW_LAPS:
        # Calculate interval metrics
        fast_lap_data = [laps[i - 1] for i in fast_laps if i <= len(laps)]
        speed_values = [
            lap.get("average_speed", 0) or 0
            for lap in fast_lap_data
            if lap.get("average_speed")
        ]
        avg_interval_speed = (
            sum(speed_values) / len(speed_values) if speed_values else 0
        )

        hr_values = [
            lap.get("average_heartrate")
            for lap in fast_lap_data
            if lap.get("average_heartrate") is not None
        ]
        avg_interval_hr = sum(hr_values) / len(hr_values) if hr_values else None

        total_interval_distance = sum(
            (lap.get("distance") or 0) for lap in fast_lap_data
        )
        total_interval_time = sum(
            (lap.get("moving_time") or lap.get("elapsed_time") or 0)
            for lap in fast_lap_data
        )

        return {
            "activity_id": laps[0].get("activity_id"),
            "athlete_id": laps[0].get("athlete_id"),
            "num_intervals": len(fast_laps),
            "interval_lap_indices": fast_laps,
            "recovery_lap_indices": slow_laps,
            # Keep legacy key plus explicit speed for clarity
            "average_interval_pace_ms": avg_interval_speed or None,
            "average_interval_speed": avg_interval_speed or None,
            "total_interval_distance_km": total_interval_distance or 0.0,
            "total_interval_time_s": total_interval_time or None,
            "average_interval_heartrate": avg_interval_hr,
        }

    return None


def extract_hr_stream_data(
    activity_data: Dict[str, Any], athlete_id: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Extract and analyze heart rate stream data."""
    streams = activity_data.get("streams", {})
    hr_stream = streams.get("heartrate", {})

    if not hr_stream or "data" not in hr_stream:
        return None

    hr_data = hr_stream["data"]
    if not hr_data or len(hr_data) == 0:
        return None

    activity_id = activity_data.get("id")

    return {
        "activity_id": activity_id,
        "athlete_id": athlete_id,
        "hr_samples": len(hr_data),
        "min_hr": min(hr_data),
        "max_hr": max(hr_data),
        "avg_hr": sum(hr_data) / len(hr_data),
        "hr_data": hr_data,  # Store full time series for later analysis
    }


def calculate_hr_zones(
    hr_data: Dict[str, Any],
    threshold_hr: Optional[int] = None,
    athlete_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Calculate time spent in each HR zone."""
    if not hr_data or "hr_data" not in hr_data:
        return {}

    hr_values = hr_data["hr_data"]
    max_hr = hr_data["max_hr"]

    # If threshold HR is provided, use it; otherwise estimate from max HR
    if threshold_hr:
        threshold = threshold_hr
    else:
        threshold = max_hr * 0.88  # Rough estimate: threshold is ~88% of max HR

    # Define zones based on threshold HR
    zones = {
        "zone_1": (0, threshold * 0.6),  # Recovery
        "zone_2": (threshold * 0.6, threshold * 0.7),  # Aerobic
        "zone_3": (threshold * 0.7, threshold * 0.8),  # Tempo
        "zone_4": (threshold * 0.8, threshold * 0.9),  # Threshold
        "zone_5": (threshold * 0.9, max_hr + 1),  # VO2 Max
    }

    zone_counts = {f"zone_{i}": 0 for i in range(1, 6)}

    for hr in hr_values:
        for zone_name, (min_hr, max_hr_zone) in zones.items():
            if min_hr <= hr < max_hr_zone:
                zone_counts[zone_name] += 1
                break

    total_samples = len(hr_values)
    zone_percentages = {
        f"zone_{i}_pct": (
            (zone_counts[f"zone_{i}"] / total_samples * 100) if total_samples > 0 else 0
        )
        for i in range(1, 6)
    }

    return {
        "activity_id": hr_data["activity_id"],
        "athlete_id": athlete_id or hr_data.get("athlete_id"),
        **zone_counts,
        **zone_percentages,
    }


def identify_race_activity(
    activity: Dict[str, Any], activities_df: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    """Identify if an activity is a race based on multiple criteria.

    Args:
        activity: Activity dictionary with fields like distance, workout_type, pace_min_per_km
        activities_df: DataFrame of all activities sorted by date (for pace comparison)
    """
    distance = activity.get("distance", 0)  # in km
    workout_type = activity.get("workout_type")
    activity_id = activity.get("activity_id")
    pace_min_per_km = activity.get("pace_min_per_km")

    # Standard race distances (in km) with tolerance
    race_distances = {
        "5K": (4.8, 5.2),
        "10K": (9.8, 10.2),
        "15K": (14.8, 15.2),
        "Half Marathon": (20.8, 21.4),
        "Marathon": (41.8, 42.6),
        "50K": (49.5, 50.5),
    }

    # REQUIREMENT: Distance must match a standard race distance
    race_type = None
    for race_name, (min_dist, max_dist) in race_distances.items():
        if min_dist <= distance <= max_dist:
            race_type = race_name
            break

    # If distance doesn't match any race distance, it's not a race
    if race_type is None:
        return {
            "is_race": False,
            "race_type": None,
            "confidence": 0.0,
            "reasons": f"Distance ({distance:.2f} km) does not match any standard race distance",
        }

    is_race = False
    confidence = 0.0
    reasons = []

    # Check workout_type (Strava's own classification)
    if workout_type == 1:  # Race
        is_race = True
        confidence = 0.9
        reasons.append("Strava workout_type = Race")
    else:
        reasons.append("Strava workout_type is not Race")

    # Compare pace to surrounding activities (last 10 and next 10)
    pace_comparison_done = False
    reference_df = activities_df
    if (
        activities_df is not None
        and "athlete_id" in activities_df.columns
        and activity.get("athlete_id") is not None
    ):
        reference_df = activities_df[
            activities_df["athlete_id"] == activity.get("athlete_id")
        ].copy()
        # Ensure consistent ordering so positional slicing works
        if "start_date_dt" in reference_df.columns:
            reference_df = reference_df.sort_values("start_date_dt", ascending=False)
        elif "start_date" in reference_df.columns:
            reference_df = reference_df.sort_values("start_date", ascending=False)
        reference_df = reference_df.reset_index(drop=True)

    if (
        reference_df is not None
        and pace_min_per_km is not None
        and activity_id is not None
    ):
        try:
            # Find current activity index in sorted DataFrame
            activity_idx = reference_df[
                reference_df["activity_id"] == activity_id
            ].index

            if len(activity_idx) > 0:
                idx = activity_idx[0]
                # Get last 10 and next 10 activities (excluding current)
                start_idx = max(0, idx - 10)
                end_idx = min(len(reference_df), idx + 11)
                surrounding_activities = reference_df.iloc[start_idx:end_idx]

                # Exclude current activity
                surrounding_activities = surrounding_activities[
                    surrounding_activities["activity_id"] != activity_id
                ]

                # Get valid paces (non-null, non-zero)
                surrounding_paces = surrounding_activities["pace_min_per_km"].dropna()
                surrounding_paces = surrounding_paces[surrounding_paces > 0]

                if (
                    len(surrounding_paces) >= 5
                ):  # Need at least 5 activities for comparison
                    pace_comparison_done = True
                    avg_surrounding_pace = surrounding_paces.mean()

                    # Calculate how much faster this activity is
                    if avg_surrounding_pace > 0:
                        pace_improvement = (
                            (avg_surrounding_pace - pace_min_per_km)
                            / avg_surrounding_pace
                        ) * 100

                        # Require at least 15% faster to qualify as a race based on pace
                        if pace_improvement >= 15:
                            is_race = True
                            # Massive confidence boost based on pace difference
                            pace_confidence = min(0.95, 0.5 + (pace_improvement / 100))
                            confidence = max(confidence, pace_confidence)
                            reasons.append(
                                f"Pace {pace_improvement:.1f}% faster than surrounding activities"
                            )
                        else:
                            reasons.append(
                                f"Pace only {pace_improvement:.1f}% faster than surrounding activities (need ≥15%)"
                            )
                else:
                    reasons.append(
                        f"Not enough surrounding activities for pace comparison (found {len(surrounding_paces)}, need ≥5)"
                    )
            else:
                reasons.append(
                    "Activity not found in sorted activities list for pace comparison"
                )
        except Exception as e:
            # If pace comparison fails, continue with other checks
            print(f"Error comparing pace for activity {activity_id}: {e}")
            reasons.append(f"Error during pace comparison: {str(e)}")
    else:
        if pace_min_per_km is None:
            reasons.append("No pace data available for comparison")
        elif activity_id is None:
            reasons.append("No activity ID available for comparison")
        else:
            reasons.append("No activities DataFrame available for pace comparison")

    # If we have distance match but no other indicators, give low confidence
    if is_race and confidence < 0.3:
        confidence = 0.3
        reasons.append("Distance matches race distance")

    # If not identified as race but distance matches, explain why
    if not is_race:
        if not pace_comparison_done:
            reasons.insert(0, f"Distance matches {race_type} but")
        else:
            reasons.insert(
                0,
                f"Distance matches {race_type} but pace comparison did not meet threshold",
            )

    return {
        "is_race": is_race,
        "race_type": race_type,
        "confidence": confidence,
        "reasons": ", ".join(reasons) if reasons else "No reasons available",
    }


def calculate_derived_metrics(activity: Dict[str, Any]) -> Dict[str, Any]:
    """Calculate derived metrics from activity data."""
    distance = activity.get("distance", 0)  # km
    average_speed = activity.get("average_speed", 0)  # m/s

    # Calculate pace (min/km)
    pace_min_per_km = None
    if average_speed and average_speed > 0:
        pace_min_per_km = (1000 / average_speed) / 60  # min/km

    # Calculate pace (min/mile)
    pace_min_per_mile = None
    if pace_min_per_km:
        pace_min_per_mile = pace_min_per_km * 1.60934

    # Elevation gain per km
    elevation_gain_per_km = None
    try:
        if distance > 0.001:  # Avoid division by very small numbers
            elevation_gain = activity.get("total_elevation_gain", 0)
            elevation_gain_per_km = elevation_gain / distance
    except (ZeroDivisionError, ValueError, TypeError):
        elevation_gain_per_km = None

    # Convert start_date to datetime for easier manipulation
    start_date = None
    if activity.get("start_date"):
        try:
            start_date = pd.to_datetime(activity.get("start_date"))
        except (ValueError, TypeError):
            pass

    return {
        "pace_min_per_km": pace_min_per_km,
        "pace_min_per_mile": pace_min_per_mile,
        "elevation_gain_per_km": elevation_gain_per_km,
        "start_date_dt": start_date,
    }


def transform_all_activities(
    apply_manual_overrides: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Transform all activity files into DataFrames.

    Args:
        apply_manual_overrides: Whether to apply manual race tagging overrides

    Returns:
        Dictionary of DataFrames (activities, laps, intervals, hr_zones)
    """
    activity_sources = discover_activity_directories()
    if not activity_sources:
        return {}

    activities_list: List[Dict[str, Any]] = []
    laps_list: List[Dict[str, Any]] = []
    intervals_list: List[Dict[str, Any]] = []
    hr_streams_list: List[Dict[str, Any]] = []
    hr_zones_list: List[Dict[str, Any]] = []

    stats = {
        "total_activities": 0,
        "processed": 0,
        "with_laps": 0,
        "with_intervals": 0,
        "with_hr": 0,
        "races_identified": 0,
        "errors": 0,
        "athletes_processed": len(activity_sources),
        "per_athlete": {},
    }

    for athlete_id, activities_dir in activity_sources:
        athlete_name = get_athlete_display_name(athlete_id) or (
            "Primary Athlete" if athlete_id == "legacy" else athlete_id
        )
        per_athlete_stats = {
            "files": 0,
            "processed": 0,
            "with_laps": 0,
            "with_hr": 0,
        }

        for activity_file in activities_dir.glob("*.json"):
            per_athlete_stats["files"] += 1
            stats["total_activities"] += 1
            try:
                activity_id = int(activity_file.stem)
            except ValueError:
                stats["errors"] += 1
                continue

            activity_data = load_activity_file(
                activity_id, athlete_id=athlete_id, activities_dir=activities_dir
            )

            if not activity_data:
                stats["errors"] += 1
                continue

            try:
                activity_fields = extract_activity_fields(
                    activity_data, athlete_id=athlete_id, athlete_name=athlete_name
                )
                derived_metrics = calculate_derived_metrics(activity_fields)
                activity_fields.update(derived_metrics)

                race_info = identify_race_activity(activity_fields)
                activity_fields.update(race_info)

                activities_list.append(activity_fields)

                laps = extract_lap_data(activity_data, athlete_id=athlete_id)
                if laps:
                    stats["with_laps"] += 1
                    per_athlete_stats["with_laps"] += 1
                    laps_list.extend(laps)

                    interval_pattern = detect_interval_pattern(laps)
                    if interval_pattern:
                        interval_pattern["athlete_id"] = athlete_id
                        stats["with_intervals"] += 1
                        intervals_list.append(interval_pattern)

                hr_stream = extract_hr_stream_data(activity_data, athlete_id=athlete_id)
                if hr_stream:
                    stats["with_hr"] += 1
                    per_athlete_stats["with_hr"] += 1
                    hr_streams_list.append(hr_stream)

                    hr_zones = calculate_hr_zones(hr_stream, athlete_id=athlete_id)
                    if hr_zones:
                        hr_zones_list.append(hr_zones)

                stats["processed"] += 1
                per_athlete_stats["processed"] += 1

            except ZeroDivisionError:
                stats["errors"] += 1
                continue
            except Exception as e:
                print(f"Error processing {activity_file}: {e}")
                stats["errors"] += 1
                continue

        stats["per_athlete"][athlete_id] = per_athlete_stats

    # Create DataFrames
    dataframes = {}

    if activities_list:
        activities_df = pd.DataFrame(activities_list)

        # Data cleaning: Remove invalid activities
        initial_count = len(activities_df)
        # Remove activities with 0 distance or 0 time
        activities_df = activities_df[
            (activities_df["distance"] > 0) & (activities_df["moving_time"] > 0)
        ]
        removed_count = initial_count - len(activities_df)
        if removed_count > 0:
            stats["removed_invalid"] = removed_count

        # Sort by date (newest first)
        if "start_date_dt" in activities_df.columns:
            activities_df = activities_df.sort_values("start_date_dt", ascending=False)
        elif "start_date" in activities_df.columns:
            # Fallback: sort by start_date string
            activities_df = activities_df.sort_values(
                "start_date", ascending=False, na_position="last"
            )
        activities_df = activities_df.reset_index(drop=True)

        # Second pass: Re-identify races with pace comparison
        # Reset race identification stats
        stats["races_identified"] = 0
        race_info_list = []

        for idx, row in activities_df.iterrows():
            activity_dict = row.to_dict()
            # Re-identify race with pace comparison
            race_info = identify_race_activity(activity_dict, activities_df)
            race_info_list.append(race_info)

            if race_info["is_race"]:
                stats["races_identified"] += 1

        # Update race identification columns in DataFrame
        race_df = pd.DataFrame(race_info_list)
        for col in ["is_race", "race_type", "confidence", "reasons"]:
            if col in race_df.columns:
                activities_df[col] = race_df[col].values

        dataframes["activities"] = activities_df

    if laps_list:
        dataframes["laps"] = pd.DataFrame(laps_list)

    if intervals_list:
        dataframes["intervals"] = pd.DataFrame(intervals_list)

    if hr_streams_list:
        # Don't store full HR time series in DataFrame, just metadata
        hr_streams_metadata = [
            {k: v for k, v in hr.items() if k != "hr_data"} for hr in hr_streams_list
        ]
        dataframes["hr_streams"] = pd.DataFrame(hr_streams_metadata)

    if hr_zones_list:
        dataframes["hr_zones"] = pd.DataFrame(hr_zones_list)

    # Add stats to return value
    dataframes["_stats"] = stats

    return dataframes


def save_processed_data(dataframes: Dict[str, pd.DataFrame]):
    """Save processed DataFrames to CSV files."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    for name, df in dataframes.items():
        if name.startswith("_"):  # Skip metadata like _stats
            continue

        if df is not None and not df.empty:
            output_file = PROCESSED_DATA_DIR / f"{name}.csv"
            df.to_csv(output_file, index=False)
            print(f"Saved {name} to {output_file}")


def load_processed_data() -> Dict[str, pd.DataFrame]:
    """Load processed DataFrames from CSV files."""
    dataframes = {}

    for csv_file in PROCESSED_DATA_DIR.glob("*.csv"):
        name = csv_file.stem
        try:
            df = pd.read_csv(csv_file)
            # Convert datetime columns if they exist
            if "start_date_dt" in df.columns:
                df["start_date_dt"] = pd.to_datetime(
                    df["start_date_dt"], errors="coerce"
                )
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
                                    df["start_date_dt"]
                                    .dt.tz_convert("UTC")
                                    .dt.tz_localize(None)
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
            dataframes[name] = df
        except Exception:
            continue

    return dataframes

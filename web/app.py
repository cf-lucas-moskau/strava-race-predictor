"""Flask web application for Strava OAuth and activity fetching."""

import os
import sys
import json
import threading
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, render_template, request, redirect, url_for, jsonify
from flask_cors import CORS
import pandas as pd
from src.config import get_strava_auth_url, PROJECT_ROOT
from src.strava_api import StravaAPI
from src.data_transformer import (
    transform_all_activities,
    save_processed_data,
    load_processed_data,
)

app = Flask(__name__)
app.secret_key = os.urandom(24)  # For session management
CORS(app)

# Global state for progress tracking
fetch_progress = {
    "status": "idle",  # idle, fetching_list, fetching_details, complete, error
    "current": 0,
    "total": 0,
    "list_progress": {
        "pages_fetched": 0,
        "activities_found": 0,
        "current_page": 0,
    },
    "activities": [],
    "error": None,
}

transform_progress = {
    "status": "idle",  # idle, processing, complete, error
    "stats": None,
    "error": None,
}

strava_api = StravaAPI()


def check_and_refresh_tokens():
    """Check if tokens exist and are valid, refresh if expired."""
    global strava_api

    # Reload tokens from .env in case they were updated
    from dotenv import load_dotenv
    import os

    load_dotenv(override=True)  # Reload .env file

    # Get tokens directly from environment
    strava_api.access_token = os.getenv("STRAVA_ACCESS_TOKEN")
    strava_api.refresh_token = os.getenv("STRAVA_REFRESH_TOKEN")
    expires_at_str = os.getenv("STRAVA_TOKEN_EXPIRES_AT")
    strava_api.token_expires_at = int(expires_at_str) if expires_at_str else None

    # If we have tokens, try to validate/refresh them
    if strava_api.access_token:
        try:
            # Check if token is expired and refresh if needed
            if strava_api.is_token_expired() and strava_api.refresh_token:
                strava_api.refresh_access_token()
            # Try to get athlete info to verify token works
            strava_api.get_athlete()
            return True
        except Exception as e:
            # Token is invalid, clear it
            print(f"Token validation failed: {e}")
            strava_api.access_token = None
            strava_api.refresh_token = None
            return False
    return False


@app.route("/")
def index():
    """Main page with OAuth connection."""
    # Automatically check and refresh tokens if available
    has_tokens = check_and_refresh_tokens()

    return render_template("index.html", has_tokens=has_tokens)


@app.route("/api/auth-status")
def auth_status():
    """API endpoint to check authentication status."""
    has_tokens = check_and_refresh_tokens()
    return jsonify({"authenticated": has_tokens})


@app.route("/auth")
def auth():
    """Redirect to Strava OAuth page."""
    try:
        auth_url = get_strava_auth_url()
        return redirect(auth_url)
    except ValueError as e:
        return f"Error: {e}. Please set STRAVA_CLIENT_ID in your .env file.", 400


@app.route("/callback")
def callback():
    """Handle OAuth callback from Strava."""
    code = request.args.get("code")
    error = request.args.get("error")

    if error:
        return f"Authorization failed: {error}", 400

    if not code:
        return "No authorization code provided", 400

    try:
        # Exchange code for tokens
        strava_api.exchange_code_for_token(code)
        return redirect(url_for("index"))
    except Exception as e:
        return f"Error exchanging code for token: {str(e)}", 500


@app.route("/progress")
def progress():
    """Progress tracking page."""
    return render_template("progress.html")


@app.route("/api/progress")
def api_progress():
    """API endpoint for progress updates."""
    # Update resume info if idle
    if fetch_progress["status"] == "idle":
        # Check how many activities are already fetched
        fetched_ids = get_already_fetched_activity_ids()
        fetch_progress["current"] = len(fetched_ids)

        # Check if we have an activity list
        activity_list_file = PROJECT_ROOT / "data" / "raw" / "activity_list.json"
        if activity_list_file.exists():
            try:
                with open(activity_list_file, "r") as f:
                    all_activities = json.load(f)
                fetch_progress["total"] = len(all_activities)
            except Exception:
                pass

    return jsonify(fetch_progress)


@app.route("/api/fetch", methods=["POST"])
def start_fetch():
    """Start fetching activities in background."""
    global fetch_progress

    # Check if already fetching
    if fetch_progress["status"] in ["fetching_list", "fetching_details"]:
        return jsonify({"error": "Fetch already in progress"}), 400

    # Reset progress (but keep resume info)
    current_count = fetch_progress.get("current", 0)
    total_count = fetch_progress.get("total", 0)

    # Check if we have an activity list to preserve total
    activity_list_file = PROJECT_ROOT / "data" / "raw" / "activity_list.json"
    if activity_list_file.exists() and total_count == 0:
        try:
            with open(activity_list_file, "r") as f:
                all_activities = json.load(f)
            total_count = len(all_activities)
        except Exception:
            pass

    fetch_progress = {
        "status": "idle",
        "current": current_count,  # Keep current for resume display
        "total": total_count,
        "list_progress": {
            "pages_fetched": 0,
            "activities_found": 0,
            "current_page": 0,
        },
        "activities": [],
        "error": None,
    }

    # Start background thread
    thread = threading.Thread(target=fetch_activities_background)
    thread.daemon = True
    thread.start()

    return jsonify({"status": "started", "message": "Fetch started"})


def get_already_fetched_activity_ids():
    """Get set of activity IDs that have already been fetched."""
    activities_dir = PROJECT_ROOT / "data" / "raw" / "activities"
    if not activities_dir.exists():
        return set()

    fetched_ids = set()
    for file in activities_dir.glob("*.json"):
        try:
            activity_id = int(file.stem)
            fetched_ids.add(activity_id)
        except ValueError:
            continue
    return fetched_ids


def fetch_activities_background():
    """Background task to fetch activities."""
    global fetch_progress

    try:
        # Step 1: Fetch activity list
        fetch_progress["status"] = "fetching_list"
        fetch_progress["current"] = 0
        fetch_progress["list_progress"] = {
            "pages_fetched": 0,
            "activities_found": 0,
            "current_page": 0,
        }

        # Check if we already have an activity list
        activity_list_file = PROJECT_ROOT / "data" / "raw" / "activity_list.json"
        all_activities = []

        if activity_list_file.exists():
            # Load existing list
            try:
                with open(activity_list_file, "r") as f:
                    all_activities = json.load(f)
                fetch_progress["list_progress"]["activities_found"] = len(
                    all_activities
                )
            except Exception:
                pass

        # If we don't have a list or want to refresh, fetch it
        if not all_activities:
            page = 1
            per_page = 100

            while True:
                fetch_progress["list_progress"]["current_page"] = page
                activities = strava_api.get_activities(page=page, per_page=per_page)
                if not activities:
                    break

                # Filter for running activities only
                running_activities = [a for a in activities if a.get("type") == "Run"]
                all_activities.extend(running_activities)

                fetch_progress["list_progress"]["pages_fetched"] = page
                fetch_progress["list_progress"]["activities_found"] = len(
                    all_activities
                )

                # Limit to 1000 activities
                if len(all_activities) >= 1000:
                    all_activities = all_activities[:1000]
                    break

                page += 1

                # If we got fewer than per_page, we're done
                if len(activities) < per_page:
                    break

            # Save activity list
            with open(activity_list_file, "w") as f:
                json.dump(all_activities, f, indent=2)

        fetch_progress["total"] = len(all_activities)
        fetch_progress["status"] = "fetching_details"

        # Step 2: Fetch individual activity details with resume support
        activities_dir = PROJECT_ROOT / "data" / "raw" / "activities"
        activities_dir.mkdir(parents=True, exist_ok=True)

        # Get already fetched activity IDs
        fetched_ids = get_already_fetched_activity_ids()
        fetch_progress["current"] = len(fetched_ids)

        for idx, activity in enumerate(all_activities, 1):
            activity_id = activity["id"]
            activity_name = activity.get("name", f"Activity {activity_id}")

            # Skip if already fetched
            if activity_id in fetched_ids:
                fetch_progress["activities"].append(
                    {
                        "id": activity_id,
                        "name": activity_name,
                        "status": "skipped",
                    }
                )
                continue

            try:
                # Fetch detailed activity data
                detailed_activity = strava_api.get_activity(activity_id)

                # Try to fetch streams (may fail if no HR data, etc.)
                try:
                    streams = strava_api.get_activity_streams(activity_id)
                    detailed_activity["streams"] = streams
                except Exception:
                    pass  # Streams are optional

                # Save to file
                activity_file = activities_dir / f"{activity_id}.json"
                with open(activity_file, "w") as f:
                    json.dump(detailed_activity, f, indent=2)

                # Update progress
                fetch_progress["current"] = idx
                fetch_progress["activities"].append(
                    {
                        "id": activity_id,
                        "name": activity_name,
                        "status": "success",
                    }
                )

            except Exception as e:
                fetch_progress["activities"].append(
                    {
                        "id": activity_id,
                        "name": activity_name,
                        "status": "error",
                        "error": str(e),
                    }
                )

        fetch_progress["status"] = "complete"

    except Exception as e:
        fetch_progress["status"] = "error"
        fetch_progress["error"] = str(e)


@app.route("/dashboard")
def dashboard():
    """Data transformation dashboard."""
    return render_template("dashboard.html")


@app.route("/api/transform", methods=["POST"])
def start_transform():
    """Start transforming activities in background."""
    global transform_progress

    if transform_progress["status"] == "processing":
        return jsonify({"error": "Transformation already in progress"}), 400

    transform_progress = {
        "status": "processing",
        "stats": None,
        "error": None,
    }

    # Start background thread
    thread = threading.Thread(target=transform_activities_background)
    thread.daemon = True
    thread.start()

    return jsonify({"status": "started", "message": "Transformation started"})


def transform_activities_background():
    """Background task to transform activities."""
    global transform_progress

    try:
        # Transform all activities
        dataframes = transform_all_activities()

        # Extract stats
        stats = dataframes.pop("_stats", {})

        # Save processed data
        save_processed_data(dataframes)

        transform_progress["status"] = "complete"
        transform_progress["stats"] = stats

    except Exception as e:
        transform_progress["status"] = "error"
        transform_progress["error"] = str(e)


@app.route("/api/transform-status")
def transform_status():
    """Get transformation status and stats."""
    return jsonify(transform_progress)


@app.route("/api/dashboard-data")
def dashboard_data():
    """Get dashboard data (processed data statistics)."""
    try:
        dataframes = load_processed_data()

        print(f"Loaded {len(dataframes)} dataframes: {list(dataframes.keys())}")

        if not dataframes:
            return jsonify({"dataframes": {}})

        # Apply manual race overrides to activities DataFrame
        if "activities" in dataframes and dataframes["activities"] is not None:
            from src.race_overrides import apply_race_overrides

            dataframes["activities"] = apply_race_overrides(dataframes["activities"])

        stats = {}
        for name, df in dataframes.items():
            print(
                f"Processing dataframe: {name}, shape: {df.shape if df is not None else 'None'}"
            )
            if df is not None and not df.empty:
                try:
                    # Convert NaN to None for JSON serialization
                    sample_df = df.head(5).copy()
                    # Convert to dict first, then clean NaN values
                    sample_dict = sample_df.to_dict(orient="records")
                    # Clean up any NaN values in the dict
                    for record in sample_dict:
                        for key, value in list(record.items()):
                            # Handle NaN, NaT, and other pandas null types
                            try:
                                if pd.isna(value):
                                    record[key] = None
                                # Also handle numpy types that might not serialize well
                                elif hasattr(value, "item") and not isinstance(
                                    value, (str, int, float, bool)
                                ):
                                    try:
                                        record[key] = value.item()
                                    except (ValueError, AttributeError):
                                        pass
                            except (TypeError, ValueError):
                                # If pd.isna fails, try the old way
                                if value != value:  # NaN check
                                    record[key] = None

                    stats[name] = {
                        "count": len(df),
                        "columns": list(df.columns),
                        "sample": sample_dict,
                    }
                    print(f"Successfully processed {name}: {len(df)} records")
                except Exception as e:
                    print(f"Error processing dataframe {name}: {e}")
                    import traceback

                    print(traceback.format_exc())
                    continue
            else:
                print(f"Skipping {name}: df is None or empty")

        print(f"Returning stats for {len(stats)} dataframes: {list(stats.keys())}")
        return jsonify({"dataframes": stats})
    except Exception as e:
        import traceback

        print(f"Error in dashboard_data: {e}")
        print(traceback.format_exc())
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route("/api/inspect-activity/<int:activity_id>")
def inspect_activity(activity_id):
    """Inspect a specific activity's data including interval patterns."""
    try:
        from src.data_transformer import (
            load_activity_file,
            extract_lap_data,
            detect_interval_pattern,
        )

        # Load raw activity data
        activity_data = load_activity_file(activity_id)
        if not activity_data:
            return jsonify({"error": f"Activity {activity_id} not found"}), 404

        # Extract activity info
        activity_info = {
            "id": activity_data.get("id"),
            "name": activity_data.get("name"),
            "distance": activity_data.get("distance", 0) / 1000,  # km
            "moving_time": activity_data.get("moving_time", 0),
            "average_speed": activity_data.get("average_speed", 0),
            "average_heartrate": activity_data.get("average_heartrate"),
            "start_date": activity_data.get("start_date"),
        }

        # Extract lap data
        laps = extract_lap_data(activity_data)

        # Detect interval pattern
        interval_pattern = detect_interval_pattern(laps) if laps else None

        # Get processed data if available
        dataframes = load_processed_data()
        processed_laps = None
        processed_intervals = None

        if "laps" in dataframes:
            activity_laps = dataframes["laps"][
                dataframes["laps"]["activity_id"] == activity_id
            ]
            if not activity_laps.empty:
                processed_laps = activity_laps.to_dict(orient="records")
                # Clean up any NaN values
                for record in processed_laps:
                    for key, value in list(record.items()):
                        try:
                            if pd.isna(value):
                                record[key] = None
                        except (TypeError, ValueError):
                            if value != value:  # NaN check
                                record[key] = None

        if "intervals" in dataframes:
            activity_intervals = dataframes["intervals"][
                dataframes["intervals"]["activity_id"] == activity_id
            ]
            if not activity_intervals.empty:
                processed_intervals = activity_intervals.to_dict(orient="records")
                # Clean up any NaN values
                for record in processed_intervals:
                    for key, value in list(record.items()):
                        try:
                            if pd.isna(value):
                                record[key] = None
                        except (TypeError, ValueError):
                            if value != value:  # NaN check
                                record[key] = None

        # Get race identification if available
        race_info = None
        if "activities" in dataframes:
            activity_row = dataframes["activities"][
                dataframes["activities"]["activity_id"] == activity_id
            ]
            if not activity_row.empty:
                row = activity_row.iloc[0]
                # Clean up NaN values
                race_type = row.get("race_type")
                if pd.isna(race_type):
                    race_type = None
                reasons = row.get("reasons")
                if pd.isna(reasons):
                    reasons = None
                confidence = row.get("confidence", 0)
                if pd.isna(confidence):
                    confidence = 0
                else:
                    confidence = float(confidence)

                race_info = {
                    "is_race": bool(row.get("is_race", False)),
                    "race_type": race_type,
                    "confidence": confidence,
                    "reasons": reasons,
                }

        return jsonify(
            {
                "activity": activity_info,
                "laps": laps,
                "interval_pattern": interval_pattern,
                "race_info": race_info,
                "processed_laps": processed_laps,
                "processed_intervals": processed_intervals,
            }
        )
    except Exception as e:
        import traceback

        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route("/api/activity-list")
def activity_list():
    """Get list of activities for inspection."""
    try:
        dataframes = load_processed_data()

        if "activities" not in dataframes or dataframes["activities"].empty:
            return jsonify({"activities": []})

        activities_df = dataframes["activities"]

        # Apply manual race overrides
        from src.race_overrides import apply_race_overrides

        activities_df = apply_race_overrides(activities_df)

        # Check which have intervals
        has_intervals = set()
        if "intervals" in dataframes and not dataframes["intervals"].empty:
            has_intervals = set(dataframes["intervals"]["activity_id"].unique())

        # Build activities list directly from the (already overridden) activities_df
        activities_list = []
        for _, row in activities_df.iterrows():
            activity_id = int(row["activity_id"])
            activities_list.append(
                {
                    "id": activity_id,
                    "name": row["name"] or f"Activity {activity_id}",
                    "distance": row.get("distance", 0),
                    "start_date": row.get("start_date"),
                    "has_intervals": activity_id in has_intervals,
                    "is_race": bool(
                        row.get("is_race", False)
                    ),  # Use the overridden value
                }
            )

        return jsonify({"activities": activities_list})
    except Exception as e:
        import traceback

        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route("/api/hr-analysis")
def hr_analysis():
    """Get heart rate analysis including threshold HR estimate."""
    try:
        from src.heart_rate_analyzer import (
            estimate_threshold_hr,
            analyze_training_distribution,
        )

        dataframes = load_processed_data()
        activities_df = dataframes.get("activities")

        if activities_df is None or activities_df.empty:
            return jsonify({"error": "No activities data available"}), 404

        # Estimate threshold HR
        threshold_hr = estimate_threshold_hr(activities_df)

        # Analyze training distribution
        training_dist = analyze_training_distribution(
            activities_df,
            dataframes.get("hr_zones"),
            threshold_hr,
            days=30,
        )

        return jsonify(
            {
                "threshold_hr": float(threshold_hr) if threshold_hr else None,
                "training_distribution": training_dist,
            }
        )
    except Exception as e:
        import traceback

        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route("/api/features")
def get_features():
    """Get engineered features for ML model training."""
    try:
        from src.feature_engineer import engineer_all_features

        dataframes = load_processed_data()

        if "activities" not in dataframes or dataframes["activities"].empty:
            return jsonify({"error": "No activities data available"}), 404

        # Engineer all features
        features_df = engineer_all_features(
            dataframes.get("activities"),
            dataframes.get("intervals"),
            dataframes.get("hr_zones"),
        )

        if features_df.empty:
            return jsonify({"error": "Failed to engineer features"}), 500

        # Get sample of features (first 10 rows)
        sample_df = features_df.head(10)

        # Convert to dict for JSON serialization
        sample_dict = sample_df.to_dict(orient="records")

        # Clean NaN values
        for record in sample_dict:
            for key, value in list(record.items()):
                try:
                    if pd.isna(value):
                        record[key] = None
                    elif hasattr(value, "item") and not isinstance(
                        value, (str, int, float, bool)
                    ):
                        try:
                            record[key] = value.item()
                        except (ValueError, AttributeError):
                            pass
                except (TypeError, ValueError):
                    if value != value:  # NaN check
                        record[key] = None

        # Get feature statistics
        import numpy as np

        feature_stats = {}
        numeric_cols = features_df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols[:20]:  # First 20 numeric columns
            feature_stats[col] = {
                "mean": (
                    float(features_df[col].mean())
                    if features_df[col].notna().any()
                    else None
                ),
                "min": (
                    float(features_df[col].min())
                    if features_df[col].notna().any()
                    else None
                ),
                "max": (
                    float(features_df[col].max())
                    if features_df[col].notna().any()
                    else None
                ),
            }

        return jsonify(
            {
                "total_activities": len(features_df),
                "total_features": len(features_df.columns),
                "feature_columns": list(features_df.columns),
                "sample": sample_dict,
                "statistics": feature_stats,
            }
        )
    except Exception as e:
        import traceback

        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route("/api/mark-race", methods=["POST"])
def mark_race():
    """Manually mark or unmark an activity as a race."""
    try:
        data = request.json
        activity_id = str(data.get("activity_id"))
        is_race = data.get("is_race", False)

        from src.race_overrides import mark_activity_as_race, mark_activity_as_not_race

        if is_race:
            mark_activity_as_race(activity_id)
            message = f"Activity {activity_id} marked as race"
        else:
            mark_activity_as_not_race(activity_id)
            message = f"Activity {activity_id} marked as NOT a race"

        return jsonify({"success": True, "message": message})

    except Exception as e:
        import traceback

        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5001))  # Default to 5001 to avoid AirPlay conflict
    app.run(debug=True, host="0.0.0.0", port=port)

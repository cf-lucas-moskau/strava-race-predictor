"""Flask web application for Strava OAuth and activity fetching."""

import os
import sys
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flask import (  # noqa: E402
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    jsonify,
)
from flask_cors import CORS  # noqa: E402
import pandas as pd  # noqa: E402
from src.config import (  # noqa: E402
    get_strava_auth_url,
    PROJECT_ROOT,
    get_athlete_activity_list_file,
    get_athlete_activities_dir,
    MODEL_HISTORY_DIR,
)
from src.athlete_store import (  # noqa: E402
    list_athletes,
    get_athlete as get_stored_athlete,
    save_profile_with_tokens,
    remove_athlete as remove_stored_athlete,
    seed_from_env_if_needed,
    has_any_athletes,
    mark_token_failure,
    mark_token_success,
    update_tokens,
)
from src.strava_api import StravaAPI  # noqa: E402
from src.data_transformer import (  # noqa: E402
    transform_all_activities,
    save_processed_data,
    load_processed_data,
)

app = Flask(__name__)
app.secret_key = os.urandom(24)  # For session management
CORS(app)

# Global state for progress tracking
fetch_progress = {
    "status": "idle",  # idle, running, complete, error
    "queue": [],
    "current_index": 0,
    "current_athlete": None,
    "athletes": {},
    "error": None,
    "started_at": None,
    "finished_at": None,
}


def _blank_athlete_progress(record):
    return {
        "athlete_id": record.get("athlete_id"),
        "display_name": record.get("display_name") or record.get("athlete_id"),
        "status": "idle",
        "current": 0,
        "total": 0,
        "list_progress": {
            "pages_fetched": 0,
            "activities_found": 0,
            "current_page": 0,
        },
        "activities": [],
        "error": None,
        "started_at": None,
        "finished_at": None,
    }


def _ensure_athlete_progress(record):
    athlete_id = str(record.get("athlete_id"))
    if athlete_id not in fetch_progress["athletes"]:
        fetch_progress["athletes"][athlete_id] = _blank_athlete_progress(record)
    return fetch_progress["athletes"][athlete_id]


def _load_model_history_summaries() -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    if not MODEL_HISTORY_DIR.exists():
        return summaries
    for history_file in sorted(
        MODEL_HISTORY_DIR.glob("*.json"), key=lambda p: p.name, reverse=True
    ):
        try:
            with open(history_file, "r") as f:
                data = json.load(f)
            summaries.append(
                {
                    "id": data.get("id") or history_file.stem,
                    "trained_at": data.get("trained_at"),
                    "target_distance": data.get("target_distance"),
                    "model_type": data.get("model_type"),
                    "n_train": data.get("n_train"),
                    "n_test": data.get("n_test"),
                    "unique_athletes": data.get("unique_athletes"),
                    "metrics": data.get("metrics", {}),
                }
            )
        except Exception as exc:
            print(f"Failed to load history file {history_file}: {exc}")
            continue
    return summaries


def _load_model_history_record(record_id: str) -> Optional[Dict[str, Any]]:
    file_path = MODEL_HISTORY_DIR / f"{record_id}.json"
    if not file_path.exists():
        return None
    try:
        with open(file_path, "r") as f:
            data = json.load(f)
        return data
    except Exception as exc:
        print(f"Failed to read model history {record_id}: {exc}")
        return None


transform_progress = {
    "status": "idle",  # idle, processing, complete, error
    "stats": None,
    "error": None,
}

strava_api = StravaAPI()


def ensure_seeded_from_env():
    try:
        seed_from_env_if_needed(lambda: strava_api.get_athlete())
    except Exception:
        pass


ensure_seeded_from_env()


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
    ensure_seeded_from_env()
    # Automatically check and refresh legacy tokens if we still rely on them
    legacy_tokens = check_and_refresh_tokens()
    has_tokens = has_any_athletes() or legacy_tokens

    return render_template("index.html", has_tokens=has_tokens)


@app.route("/api/auth-status")
def auth_status():
    """API endpoint to check authentication status."""
    ensure_seeded_from_env()
    athletes = list_athletes(include_tokens=False)
    return jsonify({"authenticated": bool(athletes), "count": len(athletes)})


@app.route("/api/athletes", methods=["GET", "POST"])
def api_athletes():
    """Manage stored athlete tokens."""
    ensure_seeded_from_env()

    if request.method == "GET":
        return jsonify({"athletes": list_athletes(include_tokens=False)})

    data = request.get_json() or {}
    access_token = (data.get("access_token") or "").strip()
    refresh_token = (data.get("refresh_token") or "").strip()
    label = (data.get("label") or data.get("display_name") or "").strip()
    expires_at = data.get("expires_at")

    if not access_token or not refresh_token:
        return (
            jsonify({"error": "access_token and refresh_token are required"}),
            400,
        )

    expires_int = None
    if expires_at not in (None, ""):
        try:
            expires_int = int(expires_at)
        except (TypeError, ValueError):
            return jsonify({"error": "expires_at must be an integer timestamp"}), 400

    temp_api = StravaAPI(
        access_token=access_token,
        refresh_token=refresh_token,
        token_expires_at=expires_int,
        token_saver=None,
    )

    try:
        profile = temp_api.get_athlete()
    except Exception as exc:
        return jsonify({"error": f"Unable to validate tokens: {exc}"}), 400

    try:
        record = save_profile_with_tokens(
            profile,
            access_token,
            refresh_token,
            expires_int,
            label=label,
            source="manual_form",
        )
        mark_token_success(record["athlete_id"])
    except Exception as exc:
        return jsonify({"error": f"Failed to save athlete: {exc}"}), 500

    safe_record = get_stored_athlete(record["athlete_id"], include_tokens=False)
    return jsonify({"athlete": safe_record}), 201


@app.route("/api/athletes/<athlete_id>", methods=["DELETE"])
def delete_athlete(athlete_id):
    """Remove a stored athlete."""
    removed = remove_stored_athlete(athlete_id)
    if not removed:
        return jsonify({"error": f"Athlete {athlete_id} not found"}), 404
    return jsonify({"deleted": True})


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
    available_athletes = list_athletes(include_tokens=False)
    return render_template("progress.html", athletes=available_athletes)


@app.route("/models")
def models_page():
    """Models dashboard page."""
    return render_template("models.html")


@app.route("/api/progress")
def api_progress():
    """API endpoint for progress updates."""
    if fetch_progress["status"] == "idle":
        fetch_progress["queue"] = []
        fetch_progress["current_athlete"] = None
        fetch_progress["athletes"] = {}
        for record in list_athletes(include_tokens=False):
            entry = _ensure_athlete_progress(record)
            entry.update(
                {
                    "status": "idle",
                    "activities": [],
                    "error": None,
                    "current": len(
                        get_already_fetched_activity_ids(record["athlete_id"])
                    ),
                    "total": len(load_cached_activity_list(record["athlete_id"])),
                }
            )
    return jsonify(fetch_progress)


@app.route("/api/fetch", methods=["POST"])
def start_fetch():
    """Start fetching activities in background."""
    global fetch_progress

    if fetch_progress["status"] == "running":
        return jsonify({"error": "Fetch already in progress"}), 400

    data = request.get_json() or {}
    requested_ids = data.get("athlete_ids")
    if requested_ids:
        athlete_ids = [str(a_id) for a_id in requested_ids]
    else:
        athlete_ids = [
            str(record["athlete_id"]) for record in list_athletes(include_tokens=False)
        ]

    if not athlete_ids:
        return jsonify({"error": "No athletes configured"}), 400

    # Reset athlete progress entries for new run
    fetch_progress["athletes"] = {}

    # Validate athletes have tokens
    valid_ids = []
    for athlete_id in athlete_ids:
        record = get_stored_athlete(athlete_id, include_tokens=True)
        if not record or not record.get("access_token"):
            return (
                jsonify(
                    {
                        "error": f"Athlete {athlete_id} is missing tokens. Please re-add their credentials."
                    }
                ),
                400,
            )
        valid_ids.append(athlete_id)
        fetch_progress["athletes"][athlete_id] = _blank_athlete_progress(record)

    fetch_progress.update(
        {
            "status": "running",
            "queue": valid_ids,
            "current_index": 0,
            "current_athlete": None,
            "error": None,
            "started_at": datetime.utcnow().isoformat() + "Z",
            "finished_at": None,
        }
    )

    thread = threading.Thread(target=fetch_activities_background, args=(valid_ids,))
    thread.daemon = True
    thread.start()

    return jsonify({"status": "started", "message": "Fetch started"})


def get_already_fetched_activity_ids(athlete_id: str):
    """Get set of activity IDs already fetched for an athlete."""
    activities_dir = get_athlete_activities_dir(athlete_id)
    fetched_ids = set()
    for file in activities_dir.glob("*.json"):
        try:
            activity_id = int(file.stem)
            fetched_ids.add(activity_id)
        except ValueError:
            continue
    return fetched_ids


def load_cached_activity_list(athlete_id: str):
    """Load cached activity list for an athlete if it exists."""
    activity_list_file = get_athlete_activity_list_file(athlete_id)
    if not activity_list_file.exists():
        return []
    try:
        with open(activity_list_file, "r") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
    except Exception:
        return []
    return []


def create_strava_client_for_athlete(record: Dict[str, Any]) -> StravaAPI:
    """Instantiate a StravaAPI client for a specific athlete."""
    athlete_id = str(record.get("athlete_id"))

    def token_saver(**kwargs):
        access_token = kwargs.get("access_token")
        refresh_token = kwargs.get("refresh_token")
        expires_at = kwargs.get("expires_at")
        if access_token and refresh_token:
            update_tokens(athlete_id, access_token, refresh_token, expires_at)

    return StravaAPI(
        access_token=record.get("access_token"),
        refresh_token=record.get("refresh_token"),
        token_expires_at=record.get("expires_at"),
        token_saver=token_saver,
    )


def _append_activity_status(progress_entry: Dict[str, Any], details: Dict[str, Any]):
    activities = progress_entry.get("activities", [])
    activities.append(details)
    # Keep only the last 30 entries for readability
    progress_entry["activities"] = activities[-30:]


def fetch_activities_for_record(record: Dict[str, Any]):
    """Fetch activities for a single athlete record."""
    athlete_id = str(record.get("athlete_id"))
    if not athlete_id:
        raise ValueError("Athlete record missing athlete_id")

    progress_entry = _ensure_athlete_progress(record)
    progress_entry.update({"status": "fetching_list", "error": None, "activities": []})
    progress_entry["started_at"] = datetime.utcnow().isoformat() + "Z"

    client = create_strava_client_for_athlete(record)
    activity_list = load_cached_activity_list(athlete_id)
    activity_list_file = get_athlete_activity_list_file(athlete_id)

    if not activity_list:
        page = 1
        per_page = 100
        while True:
            progress_entry["list_progress"]["current_page"] = page
            activities = client.get_activities(page=page, per_page=per_page)
            if not activities:
                break

            running_activities = [a for a in activities if a.get("type") == "Run"]
            activity_list.extend(running_activities)

            progress_entry["list_progress"]["pages_fetched"] = page
            progress_entry["list_progress"]["activities_found"] = len(activity_list)

            if len(activity_list) >= 1000:
                activity_list = activity_list[:1000]
                break

            page += 1
            if len(activities) < per_page:
                break

        with open(activity_list_file, "w") as f:
            json.dump(activity_list, f, indent=2)

    progress_entry["total"] = len(activity_list)
    progress_entry["status"] = "fetching_details"

    activities_dir = get_athlete_activities_dir(athlete_id)
    fetched_ids = get_already_fetched_activity_ids(athlete_id)

    for idx, activity in enumerate(activity_list, 1):
        activity_id = activity["id"]
        activity_name = activity.get("name", f"Activity {activity_id}")

        if activity_id in fetched_ids:
            _append_activity_status(
                progress_entry,
                {
                    "athlete_id": athlete_id,
                    "id": activity_id,
                    "name": activity_name,
                    "status": "skipped",
                },
            )
            progress_entry["current"] = idx
            continue

        try:
            detailed_activity = client.get_activity(activity_id)
            try:
                streams = client.get_activity_streams(activity_id)
                detailed_activity["streams"] = streams
            except Exception:
                pass

            activity_file = activities_dir / f"{activity_id}.json"
            with open(activity_file, "w") as f:
                json.dump(detailed_activity, f, indent=2)

            _append_activity_status(
                progress_entry,
                {
                    "athlete_id": athlete_id,
                    "id": activity_id,
                    "name": activity_name,
                    "status": "success",
                },
            )
        except Exception as exc:
            _append_activity_status(
                progress_entry,
                {
                    "athlete_id": athlete_id,
                    "id": activity_id,
                    "name": activity_name,
                    "status": "error",
                    "error": str(exc),
                },
            )

        progress_entry["current"] = idx

    progress_entry["status"] = "complete"
    progress_entry["finished_at"] = datetime.utcnow().isoformat() + "Z"


def fetch_activities_background(athlete_ids: List[str]):
    """Background task to fetch activities for multiple athletes."""
    global fetch_progress

    try:
        for idx, athlete_id in enumerate(athlete_ids):
            fetch_progress["current_index"] = idx
            fetch_progress["current_athlete"] = athlete_id
            record = get_stored_athlete(athlete_id, include_tokens=True)

            if not record:
                entry = fetch_progress["athletes"].setdefault(
                    athlete_id,
                    {
                        "athlete_id": athlete_id,
                        "display_name": athlete_id,
                    },
                )
                entry["status"] = "error"
                entry["error"] = "Athlete not found"
                continue

            entry = _ensure_athlete_progress(record)
            try:
                fetch_activities_for_record(record)
                mark_token_success(athlete_id)
            except Exception as exc:
                entry["status"] = "error"
                entry["error"] = str(exc)
                entry["finished_at"] = datetime.utcnow().isoformat() + "Z"
                mark_token_failure(athlete_id, str(exc))
                continue

        fetch_progress["status"] = "complete"
        fetch_progress["current_athlete"] = None
        fetch_progress["finished_at"] = datetime.utcnow().isoformat() + "Z"

    except Exception as exc:
        fetch_progress["status"] = "error"
        fetch_progress["error"] = str(exc)
        fetch_progress["current_athlete"] = None
        fetch_progress["finished_at"] = datetime.utcnow().isoformat() + "Z"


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

        activities_df = activities_df.copy()
        if "athlete_id" not in activities_df.columns:
            activities_df["athlete_id"] = "legacy"
        else:
            activities_df["athlete_id"] = (
                activities_df["athlete_id"].fillna("legacy").astype(str)
            )

        hr_zones_df = dataframes.get("hr_zones")
        if hr_zones_df is not None and not hr_zones_df.empty:
            hr_zones_df = hr_zones_df.copy()
            if "athlete_id" not in hr_zones_df.columns:
                hr_zones_df["athlete_id"] = "legacy"
            else:
                hr_zones_df["athlete_id"] = (
                    hr_zones_df["athlete_id"].fillna("legacy").astype(str)
                )

        athlete_display = {}
        try:
            for record in list_athletes(include_tokens=False):
                athlete_display[str(record["athlete_id"])] = record.get("display_name")
        except Exception:
            pass

        overall_threshold = estimate_threshold_hr(activities_df)
        overall_distribution = analyze_training_distribution(
            activities_df,
            hr_zones_df,
            overall_threshold,
            days=30,
        )

        athlete_summaries = []
        for athlete_id, group in activities_df.groupby("athlete_id"):
            group_zones = (
                hr_zones_df[hr_zones_df["athlete_id"] == athlete_id]
                if hr_zones_df is not None
                else None
            )
            athlete_threshold = estimate_threshold_hr(group)
            athlete_distribution = analyze_training_distribution(
                group,
                group_zones,
                athlete_threshold,
                days=30,
            )

            display_name = athlete_display.get(str(athlete_id))
            if not display_name:
                if (
                    "athlete_name" in group.columns
                    and group["athlete_name"].notna().any()
                ):
                    display_name = group["athlete_name"].dropna().iloc[0]
                else:
                    display_name = f"Athlete {athlete_id}"

            athlete_summaries.append(
                {
                    "athlete_id": athlete_id,
                    "display_name": display_name,
                    "threshold_hr": (
                        float(athlete_threshold) if athlete_threshold else None
                    ),
                    "training_distribution": athlete_distribution,
                }
            )

        return jsonify(
            {
                "overall": {
                    "threshold_hr": (
                        float(overall_threshold) if overall_threshold else None
                    ),
                    "training_distribution": overall_distribution,
                },
                "athletes": athlete_summaries,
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


@app.route("/api/features/<int:activity_id>")
def get_activity_features(activity_id: int):
    """Get engineered features for a single activity."""
    try:
        from src.feature_engineer import engineer_all_features

        dataframes = load_processed_data()
        activities_df = dataframes.get("activities")
        intervals_df = dataframes.get("intervals")
        hr_zones_df = dataframes.get("hr_zones")

        if activities_df is None or activities_df.empty:
            return jsonify({"error": "No activities data available"}), 404

        features_df = engineer_all_features(
            activities_df,
            intervals_df,
            hr_zones_df,
        )

        if features_df.empty:
            return jsonify({"error": "Failed to engineer features"}), 500

        match = features_df[features_df["activity_id"] == activity_id]
        if match.empty:
            return (
                jsonify({"error": f"Activity {activity_id} not found in features"}),
                404,
            )

        record = match.iloc[0].to_dict()

        # Clean values for JSON serialization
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
                        record[key] = str(value)
                elif hasattr(value, "isoformat"):
                    record[key] = value.isoformat()
            except (TypeError, ValueError):
                if value != value:
                    record[key] = None

        record = json.loads(json.dumps(record, default=str))

        return jsonify(
            {
                "activity_id": activity_id,
                "feature_count": len(record),
                "features": record,
            }
        )
    except Exception as e:
        import traceback

        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route("/api/interval-history/<int:activity_id>")
def get_interval_history(activity_id: int):
    """Return interval-related history used for rolling features."""
    try:
        from src.feature_engineer import engineer_all_features

        dataframes = load_processed_data()
        activities_df = dataframes.get("activities")
        intervals_df = dataframes.get("intervals")
        hr_zones_df = dataframes.get("hr_zones")

        if activities_df is None or activities_df.empty:
            return jsonify({"error": "No activities data available"}), 404

        features_df = engineer_all_features(
            activities_df,
            intervals_df,
            hr_zones_df,
        )

        if features_df.empty:
            return jsonify({"error": "Failed to engineer features"}), 500

        if "start_date_dt" not in features_df.columns:
            return jsonify({"error": "start_date_dt column missing"}), 500

        features_df = features_df.copy()
        features_df["start_date_dt"] = pd.to_datetime(
            features_df["start_date_dt"], errors="coerce"
        )

        match = features_df[features_df["activity_id"] == activity_id]
        if match.empty:
            return (
                jsonify({"error": f"Activity {activity_id} not found in features"}),
                404,
            )

        row = match.iloc[0]
        activity_date = row.get("start_date_dt")
        if pd.isna(activity_date):
            return jsonify({"error": "Activity missing start_date_dt"}), 500

        athlete_id = row.get("athlete_id")
        is_race_series = features_df.get("is_race")

        windows = [7, 14, 30, 90]
        history = {}

        for period in windows:
            lookback_start = activity_date - pd.Timedelta(days=period)
            mask = (features_df["start_date_dt"] > lookback_start) & (
                features_df["start_date_dt"] < activity_date
            )

            if athlete_id is not None and "athlete_id" in features_df.columns:
                mask = mask & (features_df["athlete_id"] == athlete_id)

            if is_race_series is not None:
                mask = mask & (is_race_series != True)  # noqa: E712

            recent = features_df.loc[
                mask,
                [
                    "activity_id",
                    "name",
                    "start_date_dt",
                    "distance",
                    "has_intervals",
                    "interval_volume_km",
                ],
            ].copy()

            recent = recent.sort_values("start_date_dt", ascending=False)

            activities = []
            for _, rec in recent.iterrows():
                has_intervals_value = rec.get("has_intervals", 0)
                if pd.isna(has_intervals_value):
                    has_intervals_value = 0

                activities.append(
                    {
                        "activity_id": int(rec.get("activity_id")),
                        "name": rec.get("name"),
                        "start_date": (
                            rec.get("start_date_dt").isoformat()
                            if pd.notna(rec.get("start_date_dt"))
                            else None
                        ),
                        "distance": (
                            float(rec.get("distance"))
                            if pd.notna(rec.get("distance"))
                            else None
                        ),
                        "has_intervals": bool(has_intervals_value),
                        "interval_volume_km": (
                            float(rec.get("interval_volume_km"))
                            if pd.notna(rec.get("interval_volume_km"))
                            else None
                        ),
                    }
                )

            rolling_col = f"interval_volume_{period}d"
            rolling_value = row.get(rolling_col)
            if pd.isna(rolling_value):
                rolling_value = None

            total_interval_volume = (
                float(recent["interval_volume_km"].sum())
                if not recent["interval_volume_km"].isna().all()
                else 0.0
            )
            interval_workouts = int((recent.get("has_intervals", 0) == 1).sum())

            history[str(period)] = {
                "activities": activities,
                "rolling_value": rolling_value,
                "activity_count": len(recent),
                "interval_workouts": interval_workouts,
                "total_interval_volume": total_interval_volume,
            }

        base_features = {
            "has_intervals": row.get("has_intervals"),
            "interval_volume_km": row.get("interval_volume_km"),
            "interval_intensity_hr": row.get("interval_intensity_hr"),
            "interval_pace_min_per_km": row.get("interval_pace_min_per_km"),
            "num_intervals": row.get("num_intervals"),
        }

        for key, value in list(base_features.items()):
            if pd.isna(value):
                base_features[key] = None
            elif hasattr(value, "item"):
                try:
                    base_features[key] = value.item()
                except (ValueError, AttributeError):
                    base_features[key] = str(value)

        response = {
            "activity_id": activity_id,
            "activity_date": activity_date.isoformat(),
            "base_features": base_features,
            "windows": history,
        }

        return jsonify(response)
    except Exception as e:
        import traceback

        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route("/api/interval-detections")
def interval_detections():
    """Return sample interval detections and current parameters."""
    try:
        from src.data_transformer import (
            MIN_INTERVAL_LAPS,
            MIN_FAST_LAPS,
            MIN_SLOW_LAPS,
            FAST_LAP_THRESHOLD,
            SLOW_LAP_THRESHOLD,
            MAX_INTERVAL_DISTANCE_VARIATION,
        )

        dataframes = load_processed_data()
        intervals_df = dataframes.get("intervals")
        activities_df = dataframes.get("activities")
        laps_df = dataframes.get("laps")

        if intervals_df is None or intervals_df.empty:
            return jsonify({"error": "No interval detections available"}), 404

        intervals_df = intervals_df.copy()

        if activities_df is not None and not activities_df.empty:
            activities_df = activities_df.copy()
            if "start_date_dt" in activities_df.columns:
                activities_df["start_date_dt"] = pd.to_datetime(
                    activities_df["start_date_dt"], errors="coerce"
                )
            elif "start_date" in activities_df.columns:
                activities_df["start_date_dt"] = pd.to_datetime(
                    activities_df["start_date"], errors="coerce"
                )
            else:
                activities_df["start_date_dt"] = pd.NaT

            meta_cols = [
                "activity_id",
                "name",
                "start_date",
                "start_date_dt",
                "distance",
                "pace_min_per_km",
                "average_heartrate",
            ]
            available_cols = [col for col in meta_cols if col in activities_df.columns]

            merged = intervals_df.merge(
                activities_df[available_cols],
                on="activity_id",
                how="left",
            )
        else:
            merged = intervals_df.copy()
            merged["start_date_dt"] = pd.NaT

        merged = merged.sort_values(
            by="start_date_dt", ascending=False, na_position="last"
        ).head(15)

        def parse_indices(value):
            if isinstance(value, list):
                return value
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                    if isinstance(parsed, list):
                        return parsed
                except json.JSONDecodeError:
                    cleaned = value.strip().strip("[]")
                    if cleaned:
                        items = []
                        for part in cleaned.split(","):
                            part = part.strip()
                            if part:
                                try:
                                    items.append(int(float(part)))
                                except ValueError:
                                    continue
                        if items:
                            return items
            return []

        def safe_float(value):
            if pd.isna(value):
                return None
            if hasattr(value, "item"):
                try:
                    value = value.item()
                except (ValueError, AttributeError):
                    pass
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        samples = []
        laps_available = laps_df is not None and not laps_df.empty

        for _, row in merged.iterrows():
            activity_id = int(row.get("activity_id"))
            interval_indices = parse_indices(row.get("interval_lap_indices"))
            recovery_indices = parse_indices(row.get("recovery_lap_indices"))

            avg_speed = safe_float(
                row.get("average_interval_speed")
                or row.get("average_interval_pace_ms")
                or 0
            )
            avg_pace = None
            if avg_speed and avg_speed > 0:
                avg_pace = (1000 / avg_speed) / 60

            lap_details = []
            lap_sample_limited = False
            if laps_available:
                activity_laps = laps_df[laps_df["activity_id"] == activity_id].copy()
                total_laps = len(activity_laps)
                if total_laps:
                    lap_sample_limited = total_laps > 20
                    lap_subset = (
                        activity_laps.sort_values("lap_index", ascending=True)
                        .head(20)
                        .copy()
                    )
                    for _, lap in lap_subset.iterrows():
                        lap_speed = safe_float(lap.get("average_speed"))
                        lap_pace = None
                        if lap_speed and lap_speed > 0:
                            lap_pace = (1000 / lap_speed) / 60

                        lap_details.append(
                            {
                                "lap_index": int(lap.get("lap_index", 0)),
                                "distance": safe_float(lap.get("distance")),
                                "elapsed_time": safe_float(lap.get("elapsed_time")),
                                "moving_time": safe_float(lap.get("moving_time")),
                                "average_speed": lap_speed,
                                "pace_min_per_km": lap_pace,
                                "average_heartrate": safe_float(
                                    lap.get("average_heartrate")
                                ),
                                "max_heartrate": safe_float(lap.get("max_heartrate")),
                            }
                        )

            sample = {
                "activity_id": activity_id,
                "name": row.get("name"),
                "start_date": row.get("start_date"),
                "distance": safe_float(row.get("distance")),
                "num_intervals": int(row.get("num_intervals", 0)),
                "interval_lap_indices": interval_indices,
                "recovery_lap_indices": recovery_indices,
                "total_interval_distance_km": safe_float(
                    row.get("total_interval_distance_km")
                ),
                "total_interval_time_s": safe_float(row.get("total_interval_time_s")),
                "average_interval_pace_min_per_km": avg_pace,
                "average_interval_heartrate": safe_float(
                    row.get("average_interval_heartrate")
                ),
                "start_date_dt": (
                    row.get("start_date_dt").isoformat()
                    if pd.notna(row.get("start_date_dt"))
                    else None
                ),
                "laps": lap_details,
                "lap_sample_limited": lap_sample_limited,
            }
            samples.append(sample)

        params = {
            "min_laps": MIN_INTERVAL_LAPS,
            "min_fast_laps": MIN_FAST_LAPS,
            "min_recovery_laps": MIN_SLOW_LAPS,
            "fast_threshold_multiplier": FAST_LAP_THRESHOLD,
            "slow_threshold_multiplier": SLOW_LAP_THRESHOLD,
            "fast_threshold_pct": round((1 - FAST_LAP_THRESHOLD) * 100, 1),
            "slow_threshold_pct": round((SLOW_LAP_THRESHOLD - 1) * 100, 1),
            "max_interval_distance_variation": MAX_INTERVAL_DISTANCE_VARIATION,
        }

        return jsonify({"detection_params": params, "samples": samples})
    except Exception as e:
        import traceback

        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route("/api/models/history")
def api_models_history():
    """List saved model training runs."""
    try:
        summaries = _load_model_history_summaries()
        return jsonify({"models": summaries})
    except Exception as e:
        import traceback

        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route("/api/models/history/<model_id>")
def api_model_history_detail(model_id):
    """Return detailed info for a single model training run."""
    try:
        record = _load_model_history_record(model_id)
        if not record:
            return jsonify({"error": "Model history not found"}), 404
        return jsonify(record)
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

"""Configuration management for Strava ML project."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"
ACTIVITIES_DIR = RAW_DATA_DIR / "activities"
ATHLETES_DIR = DATA_DIR / "athletes"
ATHLETE_TOKENS_FILE = ATHLETES_DIR / "tokens.json"
MODEL_HISTORY_DIR = MODELS_DIR / "history"

# Create directories if they don't exist
for directory in [
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    ACTIVITIES_DIR,
    ATHLETES_DIR,
    MODEL_HISTORY_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# Strava API Configuration
STRAVA_CLIENT_ID = os.getenv("STRAVA_CLIENT_ID")
STRAVA_CLIENT_SECRET = os.getenv("STRAVA_CLIENT_SECRET")
STRAVA_REDIRECT_URI = os.getenv("STRAVA_REDIRECT_URI", "http://localhost:5001/callback")

# Strava API Tokens
STRAVA_ACCESS_TOKEN = os.getenv("STRAVA_ACCESS_TOKEN")
STRAVA_REFRESH_TOKEN = os.getenv("STRAVA_REFRESH_TOKEN")
STRAVA_TOKEN_EXPIRES_AT = os.getenv("STRAVA_TOKEN_EXPIRES_AT")

# Strava API URLs
STRAVA_AUTH_URL = "https://www.strava.com/oauth/authorize"
STRAVA_TOKEN_URL = "https://www.strava.com/api/v3/oauth/token"
STRAVA_API_BASE_URL = "https://www.strava.com/api/v3"

# API Rate Limits
STRAVA_RATE_LIMIT_SHORT = 600  # requests per 15 minutes (overall)
STRAVA_RATE_LIMIT_LONG = 6000  # requests per day (overall)
STRAVA_RATE_LIMIT_READ_SHORT = 300  # read requests per 15 minutes
STRAVA_RATE_LIMIT_READ_LONG = 3000  # read requests per day


def get_strava_auth_url():
    """Generate Strava OAuth authorization URL."""
    if not STRAVA_CLIENT_ID:
        raise ValueError("STRAVA_CLIENT_ID not set in environment variables")

    params = {
        "client_id": STRAVA_CLIENT_ID,
        "redirect_uri": STRAVA_REDIRECT_URI,
        "response_type": "code",
        "scope": "activity:read_all",  # Read all activities including private ones
        "approval_prompt": "force",
    }

    query_string = "&".join([f"{k}={v}" for k, v in params.items()])
    return f"{STRAVA_AUTH_URL}?{query_string}"


def save_tokens_to_env(access_token, refresh_token, expires_at):
    """Save tokens to .env file."""
    env_file = PROJECT_ROOT / ".env"

    # Read existing .env file
    env_content = ""
    if env_file.exists():
        env_content = env_file.read_text()

    # Update or add token lines
    lines = env_content.split("\n")
    token_lines = {
        "STRAVA_ACCESS_TOKEN": access_token,
        "STRAVA_REFRESH_TOKEN": refresh_token,
        "STRAVA_TOKEN_EXPIRES_AT": str(expires_at),
    }

    updated_lines = []
    found_keys = set()

    for line in lines:
        for key, value in token_lines.items():
            if line.startswith(f"{key}="):
                updated_lines.append(f"{key}={value}")
                found_keys.add(key)
                break
        else:
            if line.strip() and not any(
                line.startswith(f"{k}=") for k in token_lines.keys()
            ):
                updated_lines.append(line)

    # Add missing keys
    for key, value in token_lines.items():
        if key not in found_keys:
            updated_lines.append(f"{key}={value}")

    # Write back to .env file
    env_file.write_text("\n".join(updated_lines) + "\n")

    # Reload environment
    load_dotenv(override=True)


def get_athlete_raw_dir(athlete_id: str) -> Path:
    """Return the raw data directory for a specific athlete."""
    athlete_dir = RAW_DATA_DIR / str(athlete_id)
    athlete_dir.mkdir(parents=True, exist_ok=True)
    return athlete_dir


def get_athlete_activity_list_file(athlete_id: str) -> Path:
    """Return path to the cached activity list for an athlete."""
    return get_athlete_raw_dir(athlete_id) / "activity_list.json"


def get_athlete_activities_dir(athlete_id: str) -> Path:
    """Return directory containing per-activity JSON for an athlete."""
    activities_dir = get_athlete_raw_dir(athlete_id) / "activities"
    activities_dir.mkdir(parents=True, exist_ok=True)
    return activities_dir

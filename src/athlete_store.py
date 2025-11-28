"""Helper utilities for managing multiple athletes' Strava tokens."""

from __future__ import annotations

import json
from datetime import datetime
from threading import RLock
from typing import Any, Callable, Dict, List, Optional

from src.config import (
    ATHLETE_TOKENS_FILE,
    STRAVA_ACCESS_TOKEN,
    STRAVA_REFRESH_TOKEN,
    STRAVA_TOKEN_EXPIRES_AT,
)

_LOCK = RLock()
_DEFAULT_STORE = {"version": 1, "athletes": {}}


def _now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _ensure_store_file() -> Dict[str, Any]:
    """Guarantee the tokens file exists and return its current contents."""
    ATHLETE_TOKENS_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not ATHLETE_TOKENS_FILE.exists():
        ATHLETE_TOKENS_FILE.write_text(json.dumps(_DEFAULT_STORE, indent=2))
        return json.loads(json.dumps(_DEFAULT_STORE))

    try:
        return json.loads(ATHLETE_TOKENS_FILE.read_text() or "{}")
    except json.JSONDecodeError:
        # Back up corrupted file and start fresh
        backup_path = ATHLETE_TOKENS_FILE.with_suffix(".bak")
        ATHLETE_TOKENS_FILE.replace(backup_path)
        ATHLETE_TOKENS_FILE.write_text(json.dumps(_DEFAULT_STORE, indent=2))
        return json.loads(json.dumps(_DEFAULT_STORE))


def _load_store() -> Dict[str, Any]:
    with _LOCK:
        store = _ensure_store_file()
        if "athletes" not in store or not isinstance(store["athletes"], dict):
            store["athletes"] = {}
        return store


def _save_store(store: Dict[str, Any]) -> None:
    with _LOCK:
        ATHLETE_TOKENS_FILE.write_text(json.dumps(store, indent=2))


def _sanitize(record: Dict[str, Any]) -> Dict[str, Any]:
    """Remove secrets before sending records to the frontend."""
    safe_keys = {
        k: v
        for k, v in record.items()
        if k
        not in {
            "access_token",
            "refresh_token",
        }
    }
    return safe_keys


def list_athletes(include_tokens: bool = False) -> List[Dict[str, Any]]:
    store = _load_store()
    athletes = []
    for key, record in store["athletes"].items():
        merged = {"athlete_id": key, **record}
        if not include_tokens:
            merged = _sanitize(merged)
        athletes.append(merged)
    athletes.sort(key=lambda x: x.get("display_name") or x.get("athlete_id"))
    return athletes


def get_athlete(athlete_id: str, include_tokens: bool = False) -> Optional[Dict[str, Any]]:
    store = _load_store()
    record = store["athletes"].get(str(athlete_id))
    if not record:
        return None
    merged = {"athlete_id": str(athlete_id), **record}
    return merged if include_tokens else _sanitize(merged)


def upsert_athlete(record: Dict[str, Any]) -> Dict[str, Any]:
    athlete_id = str(record.get("athlete_id") or "").strip()
    if not athlete_id:
        raise ValueError("athlete_id is required")

    store = _load_store()
    existing = store["athletes"].get(athlete_id, {})

    payload = {**existing, **record}
    now = _now_iso()
    payload["updated_at"] = now
    payload.setdefault("created_at", now)
    store["athletes"][athlete_id] = payload
    _save_store(store)
    return payload


def remove_athlete(athlete_id: str) -> bool:
    store = _load_store()
    if str(athlete_id) in store["athletes"]:
        del store["athletes"][str(athlete_id)]
        _save_store(store)
        return True
    return False


def update_tokens(
    athlete_id: str,
    access_token: str,
    refresh_token: str,
    expires_at: Optional[int],
) -> Dict[str, Any]:
    record = get_athlete(athlete_id, include_tokens=True)
    if not record:
        raise KeyError(f"Athlete {athlete_id} not found")

    record.update(
        {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "expires_at": int(expires_at) if expires_at else None,
        }
    )
    return upsert_athlete(record)


def seed_from_env_if_needed(
    fetch_profile: Optional[Callable[[], Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Seed the store with the legacy .env tokens if no athlete exists yet."""
    if not (STRAVA_ACCESS_TOKEN and STRAVA_REFRESH_TOKEN):
        return None

    store = _load_store()
    if store["athletes"]:
        return None

    profile = None
    if fetch_profile:
        try:
            profile = fetch_profile()
        except Exception:
            profile = None

    if profile and profile.get("id"):
        athlete_id = str(profile["id"])
        display_name = (
            f"{profile.get('firstname', '')} {profile.get('lastname', '')}".strip()
            or profile.get("username")
            or "Primary Athlete"
        )
    else:
        athlete_id = "primary"
        display_name = "Primary Athlete"

    record = {
        "athlete_id": athlete_id,
        "display_name": display_name,
        "profile": profile,
        "access_token": STRAVA_ACCESS_TOKEN,
        "refresh_token": STRAVA_REFRESH_TOKEN,
        "expires_at": int(STRAVA_TOKEN_EXPIRES_AT)
        if STRAVA_TOKEN_EXPIRES_AT
        else None,
        "source": "env",
    }
    return upsert_athlete(record)


def save_profile_with_tokens(
    profile: Dict[str, Any],
    access_token: str,
    refresh_token: str,
    expires_at: Optional[int],
    label: Optional[str] = None,
    source: str = "manual",
) -> Dict[str, Any]:
    """Persist a (profile, token) pair into the store."""
    athlete_id = str(profile.get("id") or profile.get("athlete_id") or "").strip()
    if not athlete_id:
        raise ValueError("Profile must include an athlete id")

    display_name = (
        label
        or profile.get("username")
        or f"{profile.get('firstname', '')} {profile.get('lastname', '')}".strip()
        or f"Athlete {athlete_id}"
    )
    record = {
        "athlete_id": athlete_id,
        "display_name": display_name,
        "profile": profile,
        "access_token": access_token,
        "refresh_token": refresh_token,
        "expires_at": int(expires_at) if expires_at else None,
        "source": source,
    }
    return upsert_athlete(record)


def mark_token_failure(athlete_id: str, error_message: str) -> None:
    record = get_athlete(athlete_id, include_tokens=True)
    if not record:
        return
    record["last_error"] = error_message
    record["last_error_at"] = _now_iso()
    upsert_athlete(record)


def mark_token_success(athlete_id: str) -> None:
    record = get_athlete(athlete_id, include_tokens=True)
    if not record:
        return
    record.pop("last_error", None)
    record.pop("last_error_at", None)
    record["last_success_at"] = _now_iso()
    upsert_athlete(record)


def has_any_athletes() -> bool:
    store = _load_store()
    return bool(store["athletes"])


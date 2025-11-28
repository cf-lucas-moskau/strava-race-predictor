"""Strava API client for authentication and API calls."""

import requests
import time
from datetime import datetime
from typing import Optional, Dict, Any, Callable
from src.config import (
    STRAVA_CLIENT_ID,
    STRAVA_CLIENT_SECRET,
    STRAVA_REDIRECT_URI,
    STRAVA_TOKEN_URL,
    STRAVA_API_BASE_URL,
    STRAVA_ACCESS_TOKEN,
    STRAVA_REFRESH_TOKEN,
    STRAVA_TOKEN_EXPIRES_AT,
    save_tokens_to_env,
)


class StravaAPI:
    """Client for interacting with Strava API."""

    def __init__(
        self,
        access_token: Optional[str] = None,
        refresh_token: Optional[str] = None,
        token_expires_at: Optional[int] = None,
        token_saver: Optional[
            Callable[[str, str, Optional[int]], None]
        ] = save_tokens_to_env,
    ):
        self.access_token = access_token or STRAVA_ACCESS_TOKEN
        self.refresh_token = refresh_token or STRAVA_REFRESH_TOKEN
        self.token_expires_at = token_expires_at or STRAVA_TOKEN_EXPIRES_AT
        self.token_saver = token_saver

    def exchange_code_for_token(self, code: str) -> Dict[str, Any]:
        """Exchange authorization code for access and refresh tokens."""
        data = {
            "client_id": STRAVA_CLIENT_ID,
            "client_secret": STRAVA_CLIENT_SECRET,
            "code": code,
            "grant_type": "authorization_code",
        }

        response = requests.post(STRAVA_TOKEN_URL, data=data)
        response.raise_for_status()

        token_data = response.json()

        # Save tokens to .env file
        expires_at = token_data.get(
            "expires_at", int(time.time()) + token_data.get("expires_in", 21600)
        )
        if self.token_saver:
            self.token_saver(
                access_token=token_data["access_token"],
                refresh_token=token_data["refresh_token"],
                expires_at=expires_at,
            )

        # Update instance variables
        self.access_token = token_data["access_token"]
        self.refresh_token = token_data["refresh_token"]
        self.token_expires_at = expires_at

        return token_data

    def refresh_access_token(self) -> Dict[str, Any]:
        """Refresh the access token using the refresh token."""
        if not self.refresh_token:
            raise ValueError("No refresh token available")

        data = {
            "client_id": STRAVA_CLIENT_ID,
            "client_secret": STRAVA_CLIENT_SECRET,
            "refresh_token": self.refresh_token,
            "grant_type": "refresh_token",
        }

        response = requests.post(STRAVA_TOKEN_URL, data=data)
        response.raise_for_status()

        token_data = response.json()

        # Save tokens to .env file
        expires_at = token_data.get(
            "expires_at", int(time.time()) + token_data.get("expires_in", 21600)
        )
        if self.token_saver:
            self.token_saver(
                access_token=token_data["access_token"],
                refresh_token=token_data["refresh_token"],
                expires_at=expires_at,
            )

        # Update instance variables
        self.access_token = token_data["access_token"]
        self.refresh_token = token_data["refresh_token"]
        self.token_expires_at = expires_at

        return token_data

    def is_token_expired(self) -> bool:
        """Check if the access token is expired."""
        if not self.token_expires_at:
            return True
        return int(time.time()) >= int(self.token_expires_at)

    def get_valid_token(self) -> str:
        """Get a valid access token, refreshing if necessary."""
        if not self.access_token:
            raise ValueError("No access token available. Please authenticate first.")

        if self.is_token_expired():
            self.refresh_access_token()

        return self.access_token

    def _make_request(self, method: str, endpoint: str, **kwargs) -> requests.Response:
        """Make an authenticated API request."""
        token = self.get_valid_token()
        headers = kwargs.pop("headers", {})
        headers["Authorization"] = f"Bearer {token}"

        url = f"{STRAVA_API_BASE_URL}/{endpoint.lstrip('/')}"
        response = requests.request(method, url, headers=headers, **kwargs)

        # Handle rate limiting
        if response.status_code == 429:
            retry_after = int(response.headers.get("Retry-After", 60))
            print(f"Rate limited. Waiting {retry_after} seconds...")
            time.sleep(retry_after)
            return self._make_request(method, endpoint, **kwargs)

        response.raise_for_status()
        return response

    def get_athlete(self) -> Dict[str, Any]:
        """Get authenticated athlete information."""
        response = self._make_request("GET", "/athlete")
        return response.json()

    def get_activities(self, page: int = 1, per_page: int = 100) -> list:
        """Get list of activities."""
        params = {"page": page, "per_page": per_page}
        response = self._make_request("GET", "/athlete/activities", params=params)
        return response.json()

    def get_activity(self, activity_id: int) -> Dict[str, Any]:
        """Get detailed information about a specific activity."""
        response = self._make_request("GET", f"/activities/{activity_id}")
        return response.json()

    def get_activity_streams(
        self, activity_id: int, stream_types: list = None
    ) -> Dict[str, Any]:
        """Get stream data for an activity (heart rate, pace, etc.)."""
        if stream_types is None:
            stream_types = [
                "time",
                "distance",
                "latlng",
                "altitude",
                "heartrate",
                "cadence",
                "watts",
                "temp",
            ]

        params = {"keys": ",".join(stream_types), "key_by_type": "true"}
        response = self._make_request(
            "GET", f"/activities/{activity_id}/streams", params=params
        )
        return response.json()

"""Download and validate historical weather data for FrostGrid."""

import hashlib
import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ml.config import METADATA_DIR, RAW_DATA_DIR, TIMEZONE

# Historical weather source
API_URL = "https://archive-api.open-meteo.com/v1/archive"

LOCATION = "Jaipur, Rajasthan, India"
LATITUDE = 26.9124
LONGITUDE = 75.7873

START_DATE = "2023-01-01"
END_DATE = "2025-12-31"

OUTPUT_FILE = RAW_DATA_DIR / "jaipur_weather_2023_2025.csv"
METADATA_FILE = METADATA_DIR / "weather_metadata.json"

WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
]


def create_session() -> requests.Session:
    """Create an HTTP session with automatic retry handling."""

    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )

    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))

    return session


def download_weather() -> dict:
    """Retrieve hourly historical weather data."""

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(WEATHER_VARIABLES),
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
    }

    print(f"Downloading historical weather for {LOCATION}")
    print(f"Period: {START_DATE} to {END_DATE}")

    with create_session() as session:
        response = session.get(
            API_URL,
            params=params,
            timeout=(10, 120),
        )
        response.raise_for_status()
        payload = response.json()

    if payload.get("error"):
        raise RuntimeError(payload.get("reason", "Weather API error"))

    if "hourly" not in payload:
        raise ValueError("Hourly weather data missing from API response")

    return payload


def prepare_dataframe(payload: dict) -> pd.DataFrame:
    """Convert the API response into a standard hourly dataset."""

    if payload.get("timezone") != TIMEZONE:
        raise ValueError("Unexpected timezone in API response")

    units = payload.get("hourly_units", {})

    if units.get("temperature_2m") != "°C":
        raise ValueError("Unexpected temperature unit")

    if units.get("relative_humidity_2m") != "%":
        raise ValueError("Unexpected humidity unit")

    hourly = payload["hourly"]

    df = pd.DataFrame(
        {
            "timestamp": hourly["time"],
            "temperature_c": hourly["temperature_2m"],
            "humidity_pct": hourly["relative_humidity_2m"],
        }
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise",
    ).dt.tz_localize(TIMEZONE)

    for column in ["temperature_c", "humidity_pct"]:
        df[column] = pd.to_numeric(df[column], errors="raise")

    return df


def validate_weather(df: pd.DataFrame) -> None:
    """Reject incomplete or invalid historical weather data."""

    if df.empty:
        raise ValueError("Weather dataset is empty")

    if df.isna().any().any():
        raise ValueError(
            f"Missing values detected:\n{df.isna().sum()}"
        )

    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps detected")

    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError("Timestamps are not chronologically ordered")

    expected_timestamps = pd.date_range(
        start=START_DATE,
        end=f"{END_DATE} 23:00:00",
        freq="h",
        tz=TIMEZONE,
    )

    actual_timestamps = pd.DatetimeIndex(df["timestamp"])

    if not actual_timestamps.equals(expected_timestamps):
        raise ValueError("Missing or unexpected hourly timestamps")

    numeric_values = df[
        ["temperature_c", "humidity_pct"]
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric_values).all():
        raise ValueError("Non-finite weather values detected")

    if not df["temperature_c"].between(-60, 65).all():
        raise ValueError("Temperature outside accepted bounds")

    if not df["humidity_pct"].between(0, 100).all():
        raise ValueError("Invalid relative humidity values")

    print("Weather validation passed successfully")


def save_weather(df: pd.DataFrame, payload: dict) -> None:
    """Save the dataset and reproducibility metadata."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_FILE, index=False)

    checksum = hashlib.sha256(
        OUTPUT_FILE.read_bytes()
    ).hexdigest()

    metadata = {
        "dataset_name": "Jaipur Historical Weather 2023-2025",
        "source": "Open-Meteo Historical Weather API",
        "source_url": API_URL,
        "documentation_url": (
            "https://open-meteo.com/en/docs/historical-weather-api"
        ),
        "data_type": "historical_weather",
        "energy_measurements_included": False,
        "location": LOCATION,
        "requested_coordinates": {
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
        },
        "returned_coordinates": {
            "latitude": payload.get("latitude"),
            "longitude": payload.get("longitude"),
        },
        "elevation_m": payload.get("elevation"),
        "timezone": TIMEZONE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "frequency": "hourly",
        "records": len(df),
        "columns": list(df.columns),
        "units": {
            "temperature_c": "Celsius",
            "humidity_pct": "Percent",
        },
        "downloaded_at_utc": datetime.now(
            UTC
        ).isoformat(),
        "sha256": checksum,
        "validation_status": "passed",
        "attribution": "Weather data by Open-Meteo",
        "license_review_status": "pending",
    }

    METADATA_FILE.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print(f"Dataset saved: {OUTPUT_FILE}")
    print(f"Metadata saved: {METADATA_FILE}")


def print_summary(df: pd.DataFrame) -> None:
    """Display a concise dataset quality report."""

    print("\n" + "=" * 55)
    print("FROSTGRID WEATHER DATASET SUMMARY")
    print("=" * 55)

    print(f"Total records: {len(df):,}")
    print(f"Start: {df['timestamp'].min()}")
    print(f"End: {df['timestamp'].max()}")
    print(f"Missing values: {df.isna().sum().sum()}")
    print(f"Duplicates: {df['timestamp'].duplicated().sum()}")

    print("\nTemperature statistics:")
    print(df["temperature_c"].describe().round(2))

    print("\nHumidity statistics:")
    print(df["humidity_pct"].describe().round(2))

    print("\nFirst five records:")
    print(df.head().to_string(index=False))

    print("=" * 55)


def main() -> None:
    """Execute the historical weather acquisition pipeline."""

    payload = download_weather()
    df = prepare_dataframe(payload)
    validate_weather(df)
    save_weather(df, payload)
    print_summary(df)


if __name__ == "__main__":
    main()

"""Automated tests for FrostGrid forecasting API, validation, fallbacks, and scenarios."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ml.config import ARTIFACT_DIR, HORIZON_HOURS, SCHEMA_VERSION
from ml.predict import generate_forecast
from ml.schemas import ForecastError, ForecastErrorCode, ForecastSource
from simulation.scenarios import generate_scenario


def _scenario_request(scenario_name: str, **overrides: object) -> dict:
    sc = generate_scenario(scenario_name)
    payload: dict = {
        "schema_version": SCHEMA_VERSION,
        "facility_id": "hostel-01",
        "forecast_start": sc.forecast_start,
        "timezone": "Asia/Kolkata",
        "slot_minutes": 60,
        "horizon_hours": HORIZON_HOURS,
        "capacity_kw": 60.0,
        "recent_observations": sc.recent_observations,
        "future_weather": sc.future_weather,
    }
    payload.update(overrides)
    return payload


def test_ml_forecast_generation_and_json_serialization() -> None:
    """Verify full 24h ML forecast generation, slot continuity, and JSON serialization."""
    req = _scenario_request("normal_winter_day")
    resp = generate_forecast(req)

    assert resp.forecast_source == ForecastSource.ML
    assert resp.horizon_hours == HORIZON_HOURS
    assert len(resp.forecast) == HORIZON_HOURS

    for idx, slot in enumerate(resp.forecast):
        assert slot.timestamp.tzinfo is not None
        assert slot.baseline_kw >= 0.0
        assert slot.uncertainty_kw > 0.0
        assert slot.capacity_kw == 60.0
        if idx > 0:
            diff_sec = (slot.timestamp - resp.forecast[idx - 1].timestamp).total_seconds()
            assert diff_sec == 3600.0

    # Verify clean JSON round-trip
    raw_json = resp.model_dump_json()
    parsed = json.loads(raw_json)
    assert parsed["forecast_source"] == "ml"
    assert len(parsed["forecast"]) == 24


def test_missing_weather_fallback() -> None:
    """Missing future_weather falls back to calibrated Seasonal Naive."""
    req = _scenario_request("missing_weather_forecast")
    resp = generate_forecast(req)
    assert resp.forecast_source == ForecastSource.SEASONAL_NAIVE
    assert len(resp.forecast) == HORIZON_HOURS
    assert all(slot.uncertainty_kw > 0.0 for slot in resp.forecast)

    # Disabling fallback raises structured WEATHER_UNAVAILABLE
    req_no_fb = _scenario_request("missing_weather_forecast", allow_fallback=False)
    with pytest.raises(ForecastError) as exc_info:
        generate_forecast(req_no_fb)
    assert exc_info.value.code == ForecastErrorCode.WEATHER_UNAVAILABLE


def test_insufficient_history_fallback_and_hard_failure() -> None:
    """48h history falls back to Seasonal Naive; <24h history raises INSUFFICIENT_HISTORY."""
    req = _scenario_request("insufficient_historical_observations")
    resp = generate_forecast(req)
    assert resp.forecast_source == ForecastSource.SEASONAL_NAIVE
    assert len(resp.forecast) == HORIZON_HOURS

    # Less than 24h cannot even run seasonal naive
    req_too_short = _scenario_request("insufficient_historical_observations")
    req_too_short["recent_observations"] = req_too_short["recent_observations"][-12:]
    with pytest.raises(ForecastError) as exc_info:
        generate_forecast(req_too_short)
    assert exc_info.value.code == ForecastErrorCode.INSUFFICIENT_HISTORY


def test_missing_model_and_missing_calibration_handling(tmp_path: Path) -> None:
    """Verify missing model triggers fallback while missing calibration raises error."""
    # Copy calibration only (no model) into tmp_path
    shutil.copy(
        ARTIFACT_DIR / "uncertainty_calibration.json",
        tmp_path / "uncertainty_calibration.json",
    )

    req = _scenario_request("normal_winter_day")
    resp = generate_forecast(req, artifact_dir=tmp_path)
    assert resp.forecast_source == ForecastSource.SEASONAL_NAIVE

    req_no_fb = _scenario_request("normal_winter_day", allow_fallback=False)
    with pytest.raises(ForecastError) as exc_info:
        generate_forecast(req_no_fb, artifact_dir=tmp_path)
    assert exc_info.value.code == ForecastErrorCode.MODEL_UNAVAILABLE

    # Missing calibration must NEVER silently default to zero uncertainty
    empty_dir = tmp_path / "empty_artifacts"
    empty_dir.mkdir()
    with pytest.raises(ForecastError) as exc_calib:
        generate_forecast(req, artifact_dir=empty_dir)
    assert exc_calib.value.code == ForecastErrorCode.CALIBRATION_UNAVAILABLE


def test_invalid_request_rejections() -> None:
    """Verify structured error codes for malformed/invalid inputs."""
    # Unsupported schema
    with pytest.raises(ForecastError) as exc_schema:
        generate_forecast(_scenario_request("normal_winter_day", schema_version="9.9"))
    assert exc_schema.value.code == ForecastErrorCode.UNSUPPORTED_SCHEMA
    assert exc_schema.value.to_dict()["error_code"] == "UNSUPPORTED_SCHEMA"

    # Negative demand
    bad_neg = _scenario_request("normal_winter_day")
    bad_neg["recent_observations"][0]["actual_baseline_kw"] = -5.0
    with pytest.raises(ForecastError) as exc_neg:
        generate_forecast(bad_neg)
    assert exc_neg.value.code == ForecastErrorCode.INVALID_REQUEST

    # NaN demand
    bad_nan = _scenario_request("normal_winter_day")
    bad_nan["recent_observations"][0]["actual_baseline_kw"] = float("nan")
    with pytest.raises(ForecastError) as exc_nan:
        generate_forecast(bad_nan)
    assert exc_nan.value.code == ForecastErrorCode.INVALID_REQUEST

    # Duplicate timestamps
    bad_dup = _scenario_request("normal_winter_day")
    bad_dup["recent_observations"][1]["timestamp"] = bad_dup["recent_observations"][0]["timestamp"]
    with pytest.raises(ForecastError) as exc_dup:
        generate_forecast(bad_dup)
    assert exc_dup.value.code == ForecastErrorCode.INVALID_REQUEST

    # Invalid capacity
    with pytest.raises(ForecastError) as exc_cap:
        generate_forecast(_scenario_request("normal_winter_day", capacity_kw=0.0))
    assert exc_cap.value.code == ForecastErrorCode.INVALID_REQUEST

    # Naive timestamp
    bad_tz = _scenario_request("normal_winter_day")
    bad_tz["forecast_start"] = "2025-01-15T00:00:00"
    with pytest.raises(ForecastError) as exc_tz:
        generate_forecast(bad_tz)
    assert exc_tz.value.code == ForecastErrorCode.INVALID_REQUEST


def test_operational_scenarios_and_overload_preservation() -> None:
    """Verify cold-wave, near-capacity, overload, summer, and explicit mock scenarios."""
    cold_resp = generate_forecast(_scenario_request("cold_wave"))
    assert max(s.baseline_kw for s in cold_resp.forecast) > 40.0

    near_resp = generate_forecast(_scenario_request("near_capacity_demand"))
    assert max(s.baseline_kw for s in near_resp.forecast) > 40.0

    summer_resp = generate_forecast(_scenario_request("summer_peak_demand"))
    assert max(s.baseline_kw for s in summer_resp.forecast) > 40.0

    # Overload preservation: predictions exceeding capacity_kw must NOT be clipped
    overload_req = _scenario_request("baseline_overload", capacity_kw=40.0)
    overload_resp = generate_forecast(overload_req)
    assert any(s.baseline_kw > s.capacity_kw for s in overload_resp.forecast)

    # Explicit mock mode
    mock_resp = generate_forecast(_scenario_request("normal_winter_day", is_mock=True))
    assert mock_resp.forecast_source == ForecastSource.MOCK

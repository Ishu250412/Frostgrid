

from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ml.predict import generate_forecast
from ml.schemas import ForecastRequest, ForecastError

from simulation.scenarios import generate_scenario, SCENARIO_NAMES

from optimisation.models import (
    Appliance as OptimiserAppliance,
    ForecastResponse as OptimiserForecastResponse,
    Strategy,
)
from optimisation.problem import InputValidationError
from optimisation.scheduler import optimise as run_optimisation
from optimisation.scenarios.tariff import tariff_for_slots


# ---------------------------------
# FrostGrid API Configuration
# ---------------------------------

def _as_aware(value):
    from zoneinfo import ZoneInfo
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=ZoneInfo("Asia/Kolkata"))


app = FastAPI(
    title="FrostGrid API",
    description="Intelligent Winter Energy Management System",
    version="1.0.0",
)


# ---------------------------------
# Request Models
# ---------------------------------

class ScenarioForecastRequest(BaseModel):
    scenario: str
    seed: int = 42


class OptimiseRequest(BaseModel):
    forecast: OptimiserForecastResponse
    appliances: list[OptimiserAppliance]
    strategy: Strategy = "milp"
    time_limit_s: float = Field(default=5.0, gt=0)
    schedule_version: int = Field(default=1, ge=1)


class ScenarioOptimiseRequest(BaseModel):
    scenario: str
    seed: int = 42
    strategy: Strategy = "milp"
    time_limit_s: float = Field(default=5.0, gt=0)


# ---------------------------------
# Health Check API
# ---------------------------------

@app.get("/api/v1/health")
def health_check():
    return {
        "status": "healthy",
        "service": "FrostGrid API",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------
# Mock Forecast API (legacy demo)
# ---------------------------------

@app.get("/api/v1/forecast")
def get_forecast():
    return {
        "facility_id": "hostel-001",
        "model_version": "mock-v0",
        "slots": [
            {
                "timestamp": "2026-12-17T18:00:00Z",
                "baseline_kw": 22.0,
                "uncertainty_kw": 2.0,
            },
            {
                "timestamp": "2026-12-17T19:00:00Z",
                "baseline_kw": 25.0,
                "uncertainty_kw": 2.5,
            },
        ],
        "source": "mock_data",
    }


# ---------------------------------
# ML Forecast API
# ---------------------------------

@app.post("/api/v1/forecast")
def create_forecast(request: ForecastRequest):
    try:
        response = generate_forecast(request)
        return response.model_dump(mode="json")

    except ForecastError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.to_dict(),
        ) from exc


# ---------------------------------
# Scenario-Based Forecast API
# ---------------------------------

@app.post("/api/v1/forecast/scenario")
def create_scenario_forecast(request: ScenarioForecastRequest):

    if request.scenario not in SCENARIO_NAMES:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Unknown scenario",
                "available_scenarios": list(SCENARIO_NAMES),
            },
        )

    try:
        scenario = generate_scenario(
            request.scenario,
            seed=request.seed,
        )

        forecast_request = ForecastRequest(
            facility_id=scenario.metadata["facility_id"],
            forecast_start=scenario.forecast_start,
            timezone="Asia/Kolkata",
            slot_minutes=60,
            horizon_hours=24,
            capacity_kw=scenario.metadata["capacity_kw"],
            recent_observations=scenario.recent_observations,
            future_weather=scenario.future_weather,
            allow_fallback=True,
            is_mock=False,
        )

        forecast_response = generate_forecast(forecast_request)

        return {
            "scenario": scenario.name,
            "description": scenario.description,
            "metadata": scenario.metadata,
            "forecast": forecast_response.model_dump(mode="json"),
        }

    except ForecastError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.to_dict(),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


# ---------------------------------
# Real Optimisation API
# ---------------------------------

@app.post("/api/v1/optimise")
def optimise(request: OptimiseRequest):
    try:
        result = run_optimisation(
            forecast=request.forecast.model_dump(mode="json"),
            appliances=request.appliances,
            strategy=request.strategy,
            time_limit_s=request.time_limit_s,
            schedule_version=request.schedule_version,
        )

        return result

    except InputValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.to_payload(request.forecast.facility_id),
        ) from exc


# ---------------------------------
# End-to-End Scenario Optimisation
# ---------------------------------

@app.post("/api/v1/optimise/scenario")
def optimise_scenario(request: ScenarioOptimiseRequest):

    if request.scenario not in SCENARIO_NAMES:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Unknown scenario",
                "available_scenarios": list(SCENARIO_NAMES),
            },
        )

    try:
        # 1. Generate scenario data
        scenario = generate_scenario(
            request.scenario,
            seed=request.seed,
        )

        # 2. Generate ML forecast
        forecast_request = ForecastRequest(
            facility_id=scenario.metadata["facility_id"],
            forecast_start=scenario.forecast_start,
            timezone="Asia/Kolkata",
            slot_minutes=60,
            horizon_hours=24,
            capacity_kw=scenario.metadata["capacity_kw"],
            recent_observations=scenario.recent_observations,
            future_weather=scenario.future_weather,
            allow_fallback=True,
            is_mock=False,
        )

        forecast_response = generate_forecast(forecast_request)

        # 3. Convert simulator appliance requests
        priority_mapping = {
            1: "high",
            2: "medium",
            3: "low",
            4: "low",
        }

        appliances = []

        for item in scenario.flexible_requests:
            priority_value = int(item["priority"])

            if priority_value not in priority_mapping:
                raise ValueError(
                    f"Unsupported appliance priority: {priority_value}"
                )

            earliest_slot = int(item["earliest_start_slot"])
            latest_slot = int(item["latest_end_slot"]) - 1

            appliance = OptimiserAppliance(
                appliance_id=item["appliance_id"],
                power_kw=item["power_kw"],
                required_slots=item["duration_slots"],
                earliest_slot=earliest_slot,
                latest_slot=latest_slot,
                requested_slot=earliest_slot,
                priority=priority_mapping[priority_value],
                interruptible=item["interruptible"],
            )

            appliances.append(appliance)

        # 4. Run actual optimisation
        schedule = run_optimisation(
            forecast=forecast_response.model_dump(mode="json"),
            appliances=appliances,
            tariff=tariff_for_slots(_as_aware(scenario.forecast_start), 24),
            strategy=request.strategy,
            time_limit_s=request.time_limit_s,
        )

        # 5. Return complete result
        return {
            "scenario": scenario.name,
            "description": scenario.description,
            "metadata": scenario.metadata,
            "forecast": forecast_response.model_dump(mode="json"),
            "schedule": schedule,
            "appliances": [a.model_dump(mode="json") for a in appliances],
        }

    except ForecastError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.to_dict(),
        ) from exc

    except InputValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.to_payload(
                scenario.metadata["facility_id"]
            ),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


# ---------------------------------
# Root API
# ---------------------------------

@app.get("/")
def root():
    return {
        "message": "Welcome to FrostGrid!",
        "status": "running",
        "version": "1.0.0",
    }


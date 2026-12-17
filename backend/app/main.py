
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException

from ml.predict import generate_forecast
from ml.schemas import ForecastRequest, ForecastError
from simulation.scenarios import generate_scenario, SCENARIO_NAMES
from pydantic import BaseModel, Field


# ---------------------------------
# FrostGrid API Configuration
# ---------------------------------

app = FastAPI(
    title="FrostGrid API",
    description="Intelligent Winter Energy Management System",
    version="1.0.0"
)


# ---------------------------------
# Request Data Models
# ---------------------------------

class Appliance(BaseModel):
    appliance_id: str
    power_kw: float = Field(gt=0)
    duration_slots: int = Field(gt=0)
    earliest_start: int = Field(ge=0)
    latest_end: int = Field(gt=0)
    priority: int = Field(ge=1)
    essential: bool = False
    interruptible: bool = False


class ForecastSlot(BaseModel):
    timestamp: datetime
    baseline_kw: float = Field(ge=0)
    uncertainty_kw: float = Field(ge=0)

class ScenarioForecastRequest(BaseModel):
    scenario: str
    seed: int = 42

class OptimiseRequest(BaseModel):
    facility_id: str
    capacity_kw: float = Field(gt=0)
    forecast: list[ForecastSlot]
    appliances: list[Appliance]


# ---------------------------------
# Health Check API
# ---------------------------------

@app.get("/api/v1/health")
def health_check():

    return {
        "status": "healthy",
        "service": "FrostGrid API",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


# ---------------------------------
# Forecast API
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
                "uncertainty_kw": 2.0
            },
            {
                "timestamp": "2026-12-17T19:00:00Z",
                "baseline_kw": 25.0,
                "uncertainty_kw": 2.5
            }
        ],
        "source": "mock_data"
    }
# --------------------------------
# Scenario-Based Forecast API
# --------------------------------

@app.post("/api/v1/forecast/scenario")
def create_scenario_forecast(request: ScenarioForecastRequest):

    if request.scenario not in SCENARIO_NAMES:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Unknown scenario",
                "available_scenarios": list(SCENARIO_NAMES)
            }
        )

    try:
        scenario = generate_scenario(
            request.scenario,
            seed=request.seed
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
            is_mock=False
        )

        forecast_response = generate_forecast(forecast_request)

        return {
            "scenario": scenario.name,
            "description": scenario.description,
            "metadata": scenario.metadata,
            "forecast": forecast_response.model_dump(mode="json")
        }

    except ForecastError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.to_dict()
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc
# --------------------------------
# ML Forecast API
# --------------------------------

@app.post("/api/v1/forecast")
def create_forecast(request: ForecastRequest):
    try:
        response = generate_forecast(request)
        return response.model_dump(mode="json")

    except ForecastError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.to_dict()
        ) from exc
# ---------------------------------
# Optimisation API
# ---------------------------------

@app.post("/api/v1/optimise")
def optimise(request: OptimiseRequest):

    return {
        "facility_id": request.facility_id,
        "status": "received",
        "message": "Optimisation module integration pending.",
        "appliance_count": len(request.appliances),
        "forecast_slots": len(request.forecast),
        "source": "mock_backend"
    }


# ---------------------------------
# Root API
# ---------------------------------

@app.get("/")
def root():

    return {
        "message": "Welcome to FrostGrid!",
        "status": "running",
        "version": "1.0.0"
    }

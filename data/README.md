# data
# FrostGrid Data Pipeline

## Overview

FrostGrid uses historical weather data and reproducible
simulated hostel electricity demand to develop and evaluate
its forecasting and optimisation pipeline.

## Historical Weather Dataset

- Provider: Open-Meteo Historical Weather API
- Location: Jaipur, Rajasthan, India
- Latitude: 26.9124
- Longitude: 75.7873
- Period: 2023-01-01 to 2025-12-31
- Frequency: Hourly
- Timezone: Asia/Kolkata
- Total records: 26,304

## Dataset Schema

| Column | Description | Unit |
|---|---|---|
| timestamp | Timezone-aware hourly timestamp | ISO 8601 |
| temperature_c | Historical air temperature | Celsius |
| humidity_pct | Relative humidity | Percentage |

## Data Quality

- Missing values: 0
- Duplicate timestamps: 0
- Missing hourly intervals: 0
- Temperature range: 3.0 to 46.4 Celsius
- Humidity range: 3 to 100 percent

## Reproduction

Run from the repository root:

```bash
python -m data.download_weather
```

The generated dataset is stored in:

data/raw/jaipur_weather_2023_2025.csv

Dataset provenance and SHA-256 checksum are stored in:

data/metadata/weather_metadata.json

Generated raw and processed datasets are excluded from Git.

## Attribution

Weather data provided by Open-Meteo.

Documentation:
https://open-meteo.com/en/docs/historical-weather-api

Source licensing and usage conditions are pending review.

## Limitations

Historical weather data may originate from reanalysis
products rather than direct local sensor measurements.

The weather dataset does not contain measured hostel
electricity consumption.

Hostel electricity demand will be generated using a
documented simulation model.

Performance measured on simulated energy data must not
be interpreted as independently validated real-world
forecasting accuracy.
# -*- coding: utf-8 -*-
"""
Mini API FastAPI: predição sazonal — POST /v1/forecasts/demand.
Entrada: clima + metadados leves (sem estoque obrigatório). Modelo em models/seasonal_model.json.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from seasonal_model import get_model_info, predict_seasonal, resolve_features

# --- Security: disable interactive docs in production ---
_env = os.getenv("ENVIRONMENT", "production").lower()
_docs_url = "/docs" if _env == "development" else None
_redoc_url = "/redoc" if _env == "development" else None
_openapi_url = "/openapi.json" if _env == "development" else None

app = FastAPI(
    title="Twin_one Seasonal",
    version="1.0.0",
    docs_url=_docs_url,
    redoc_url=_redoc_url,
    openapi_url=_openapi_url,
)

# --- Security: CORS – restrictive by default ---
_allowed_origins = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

# --- Security: API-key authentication ---
_API_KEY = os.getenv("TWIN_ONE_API_KEY")
_bearer_scheme = HTTPBearer(auto_error=False)


async def verify_api_key(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> None:
    """Reject the request when an API key is configured but not supplied (or wrong)."""
    if not _API_KEY:
        return  # auth disabled – no key configured
    if credentials is None or credentials.credentials != _API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class WeatherIn(BaseModel):
    temp_drop_celsius_48h: float | None = None
    forecast_window_hours: float | None = None
    temperature_celsius: float | None = None
    relative_humidity_pct: float | None = None


class ForecastDemandRequest(BaseModel):
    model_id: str | None = None
    request_version: str | None = None
    unit_id: str | None = Field(default=None, description="Opcional — rastreio; não exige estoque.")
    region_id: str | None = None
    horizon_days: int = 30
    min_confidence: float = 0.85
    consumption_history_years: int = 3
    demographics_profile: str | None = None
    weather: WeatherIn | dict | None = None
    epidemiology: dict | None = None
    inventory_snapshot: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Opcional; previsão principal usa só clima + data.",
    )
    business_rules_scope: list[str] | None = None
    reference_iso_date: str | None = Field(
        default=None,
        description="YYYY-MM-DD — define o mês; senão mês atual (UTC).",
    )


@app.get("/health")
def health():
    return {"status": "ok", "service": "twin_one_seasonal"}


@app.get("/v1/model", dependencies=[Depends(verify_api_key)])
def model_info():
    """Metadados do arquivo seasonal_model.json (gerado por build_model.py)."""
    return get_model_info()


@app.post("/v1/forecasts/demand", dependencies=[Depends(verify_api_key)])
def forecast_demand(body: ForecastDemandRequest):
    """
    Processa previsão com modelo já carregado de models/seasonal_model.json.
    Entrada típica: weather + reference_iso_date (+ epidemiology opcional).
    """
    if body.reference_iso_date:
        try:
            d = datetime.fromisoformat(body.reference_iso_date.replace("Z", "+00:00"))
            mes = d.month
        except ValueError:
            mes = datetime.now(timezone.utc).month
    else:
        mes = datetime.now(timezone.utc).month

    w = body.weather.model_dump(exclude_none=True) if isinstance(body.weather, WeatherIn) else (body.weather or {})
    temp, umid, feature_meta = resolve_features(mes, w if w else None)

    pred = predict_seasonal(mes, temp, umid)

    base_p = 1.0
    if pred.get("probabilities") and pred["predicted_medication_cluster"] in pred["probabilities"]:
        base_p = pred["probabilities"][pred["predicted_medication_cluster"]]

    epi = body.epidemiology or {}
    dengue_pct = epi.get("dengue_like_increase_pct_nearby_50km")
    epidemiology_factor = 1.0
    if dengue_pct is not None:
        try:
            epidemiology_factor = 1.0 + min(0.35, (float(dengue_pct) / 100.0) * 0.5)
        except (ValueError, TypeError):
            pass  # fall back to neutral factor

    demand_multiplier = round(0.85 + 0.35 * float(base_p) * epidemiology_factor, 4)

    items_out = []
    for row in body.inventory_snapshot:
        items_out.append(
            {
                "item_id": row.get("item_id"),
                "medicine_name": row.get("medicine_name"),
                "suggested_seasonal_demand_factor": demand_multiplier,
                "cluster_hint": pred["predicted_medication_cluster"],
            }
        )

    uid = body.unit_id if body.unit_id else None

    return {
        "model_id": body.model_id or "Twin_one",
        "request_version": body.request_version or "1.0",
        "unit_id": uid,
        "horizon_days": body.horizon_days,
        "seasonal_prediction": {
            "features": {"mes": mes, "temperatura_c": temp, "umidade_pct": umid, **feature_meta},
            "predicted_medication_cluster": pred["predicted_medication_cluster"],
            "probabilities": pred.get("probabilities"),
            "feature_importance": pred.get("feature_importance"),
        },
        "demand_adjustment": {
            "aggregate_multiplier": demand_multiplier,
            "epidemiology_factor": epidemiology_factor,
            "business_rules_applied": body.business_rules_scope or ["BR04", "BR05", "BR06"],
        },
        "inventory_forecast_items": items_out,
    }

# -*- coding: utf-8 -*-
"""
Mini API FastAPI: predição sazonal — POST /v1/forecasts/demand.
Entrada: clima + metadados leves (sem estoque obrigatório). Modelo em models/seasonal_model.json.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from seasonal_model import get_model_info, predict_seasonal, resolve_features

app = FastAPI(title="Twin_one Seasonal", version="1.0.0")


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


@app.get("/v1/model")
def model_info():
    """Metadados do arquivo seasonal_model.json (gerado por build_model.py)."""
    return get_model_info()


@app.post("/v1/forecasts/demand")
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
    epidemiology_factor = 1.0 + min(0.35, (float(dengue_pct) / 100.0) * 0.5) if dengue_pct is not None else 1.0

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

# -*- coding: utf-8 -*-
"""
Predição sazonal: carrega hiperparâmetros de models/seasonal_model.json
(gerado por build_model.py). Sem NumPy/sklearn (compatível com restrições de DLL no Windows).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

_MODEL_DIR = Path(__file__).resolve().parent / "models"
_MODEL_FILE = _MODEL_DIR / "seasonal_model.json"

_config: dict[str, Any] | None = None


def _default_config() -> dict[str, Any]:
    return {
        "prototypes": [
            {"mes": 7.0, "t": 15.0, "u": 35.0, "classe": "Antigripal / Analgésico"},
            {"mes": 5.5, "t": 22.0, "u": 60.0, "classe": "Anti-histamínico / Corticoide"},
            {"mes": 1.0, "t": 31.0, "u": 85.0, "classe": "Repositor eletrolítico / Antitérmico"},
        ],
        "weights": {"Mes": 0.34, "Temperatura": 0.33, "Umidade": 0.33},
        "softmax_tau": 1.15,
    }


def load_model_config() -> dict[str, Any]:
    """Carrega seasonal_model.json; se ausente, usa defaults (equivalente a rodar build_model.py)."""
    global _config
    if _config is not None:
        return _config
    if _MODEL_FILE.is_file():
        with open(_MODEL_FILE, encoding="utf-8") as f:
            _config = json.load(f)
    else:
        _config = _default_config()
    return _config


def get_model_info() -> dict[str, Any]:
    cfg = load_model_config()
    return {
        "schema_version": cfg.get("schema_version"),
        "model_kind": cfg.get("model_kind"),
        "built_at_utc": cfg.get("built_at_utc"),
        "weights": cfg.get("weights"),
        "prototypes_count": len(cfg.get("prototypes") or []),
        "source_file": _MODEL_FILE.name if _MODEL_FILE.is_file() else None,
    }


def _weights_tuple(cfg: dict[str, Any]) -> tuple[float, float, float]:
    w = cfg.get("weights") or {}
    return (
        float(w.get("Mes", 0.34)),
        float(w.get("Temperatura", 0.33)),
        float(w.get("Umidade", 0.33)),
    )


def _dist_mes(a: int, b: float) -> float:
    d = abs(float(a) - b)
    return min(d, 12.0 - d)


def _dist_to_proto(
    mes: int,
    t: float,
    u: float,
    p: dict[str, Any],
    w_m: float,
    w_t: float,
    w_u: float,
) -> float:
    dm = _dist_mes(mes, float(p["mes"])) / 4.0
    dt = (t - float(p["t"])) / 12.0
    du = (u - float(p["u"])) / 30.0
    return w_m * dm * dm + w_t * dt * dt + w_u * du * du


def _softmax_neg_distances(distances: list[float], tau: float) -> list[float]:
    m = min(distances)
    scaled = [-(d - m) / tau for d in distances]
    mx = max(scaled)
    exps = [math.exp(s - mx) for s in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def predict_seasonal(mes: int, temp: float, umid: float) -> dict:
    cfg = load_model_config()
    protos: list[dict[str, Any]] = list(cfg.get("prototypes") or _default_config()["prototypes"])
    w_m, w_t, w_u = _weights_tuple(cfg)
    tau = float(cfg.get("softmax_tau") or 1.15)

    dists = [_dist_to_proto(mes, temp, umid, p, w_m, w_t, w_u) for p in protos]
    probs_list = _softmax_neg_distances(dists, tau)
    probs = {str(p["classe"]): round(probs_list[i], 6) for i, p in enumerate(protos)}
    best_i = min(range(len(dists)), key=lambda i: dists[i])
    pred = str(protos[best_i]["classe"])

    importances = {"Mes": w_m, "Temperatura": w_t, "Umidade": w_u}

    return {
        "predicted_medication_cluster": pred,
        "probabilities": probs,
        "feature_importance": importances,
    }


def baseline_temp_umidade(mes: int) -> tuple[float, float]:
    if mes in (6, 7, 8):
        return 15.0, 35.0
    if mes in (12, 1, 2):
        return 31.0, 85.0
    return 22.0, 60.0


def resolve_features(
    mes: int,
    weather: dict | None,
) -> tuple[float, float, dict]:
    base_t, base_u = baseline_temp_umidade(mes)
    meta: dict = {"mes": mes, "source": "baseline"}

    if weather:
        if weather.get("temperature_celsius") is not None:
            try:
                base_t = float(weather["temperature_celsius"])
                meta["source"] = "weather.temperature_celsius"
            except (ValueError, TypeError):
                pass
        if weather.get("relative_humidity_pct") is not None:
            try:
                base_u = float(weather["relative_humidity_pct"])
                if meta["source"] == "weather.temperature_celsius":
                    meta["source"] = "weather.full"
                else:
                    meta["source"] = "weather.relative_humidity_pct"
            except (ValueError, TypeError):
                pass

        drop = weather.get("temp_drop_celsius_48h")
        if drop is not None and weather.get("temperature_celsius") is None:
            try:
                base_t = max(-5.0, base_t - float(drop) * 0.35)
                meta["temp_drop_adjustment"] = float(drop)
            except (ValueError, TypeError):
                pass

    return round(base_t, 1), round(base_u, 1), meta

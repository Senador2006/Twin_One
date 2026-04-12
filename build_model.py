# -*- coding: utf-8 -*-
"""
Gera o arquivo de modelo usado em runtime (mesma estrutura “de base de dados” do ML).

Execute uma vez (ou após mudar hiperparâmetros):
    python build_model.py

Saída: models/seasonal_model.json — carregado por seasonal_model.py na API.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "models"
OUT = MODEL_DIR / "seasonal_model.json"

# Alinhado à lógica sazonal de twin_one.py (inverno / transição / verão — hemisfério sul)
DEFAULT_CONFIG = {
    "schema_version": 1,
    "model_kind": "centroid_softmax",
    "description": "Centróides por estação + distância ponderada + softmax (sem NumPy)",
    "classes": [
        "Antigripal / Analgésico",
        "Anti-histamínico / Corticoide",
        "Repositor eletrolítico / Antitérmico",
    ],
    "prototypes": [
        {"mes": 7.0, "t": 15.0, "u": 35.0, "classe": "Antigripal / Analgésico"},
        {"mes": 5.5, "t": 22.0, "u": 60.0, "classe": "Anti-histamínico / Corticoide"},
        {"mes": 1.0, "t": 31.0, "u": 85.0, "classe": "Repositor eletrolítico / Antitérmico"},
    ],
    "weights": {"Mes": 0.34, "Temperatura": 0.33, "Umidade": 0.33},
    "softmax_tau": 1.15,
}


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cfg = {**DEFAULT_CONFIG, "built_at_utc": datetime.now(timezone.utc).isoformat()}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f"OK: {OUT}")


if __name__ == "__main__":
    main()

# Twin_One

Serviço **Python (FastAPI)** de previsão de demanda com **sazonalidade**: combina mês, temperatura, umidade e (opcionalmente) epidemiologia para sugerir um *cluster* de medicamentos e um multiplicador de demanda. O backend Node (**SUS Digital Twin API**) consome este serviço quando `TWIN_ONE_BASE_URL` está configurado.

## Requisitos

- Python 3.10+ (recomendado)
- Dependências em `requirements.txt` (`fastapi`, `uvicorn`, `pydantic`)

## Instalação

Na pasta `Twin_One`:

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

## Executar a API

```bash
uvicorn api_server:app --host 127.0.0.1 --port 8001
```

- Documentação interativa: [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)
- Health: `GET /health` → `{ "status": "ok", "service": "twin_one_seasonal" }`

## Endpoints principais

| Método | Caminho | Descrição |
|--------|---------|-----------|
| GET | `/health` | Liveness |
| GET | `/v1/model` | Metadados do modelo (`models/seasonal_model.json`) |
| POST | `/v1/forecasts/demand` | Previsão sazonal; corpo JSON com `weather`, `horizon_days`, `unit_id`, `reference_iso_date`, `epidemiology`, `inventory_snapshot`, etc. |

O backend Node encaminha requisições para `POST {TWIN_ONE_BASE_URL}/v1/forecasts/demand` (ver `backend/src/integrations/twinOne/`).

## Modelo em runtime

- **`seasonal_model.py`** — Carrega `models/seasonal_model.json` e faz inferência **sem** NumPy/scikit-learn no servidor (adequado a ambientes com restrições de DLL no Windows). Se o JSON não existir, usa configuração embutida equivalente.
- **`build_model.py`** — Gera ou atualiza `models/seasonal_model.json`. Execute após alterar hiperparâmetros:

  ```bash
  python build_model.py
  ```

- **`twin_one.py`** — Script de referência (origem Colab) com **RandomForest** e dados simulados; útil para experimentação e treino fora da API. A API em produção usa o fluxo leve em `seasonal_model.py` + JSON.

## Integração com o backend Node

No `.env` do backend (pasta `backend`):

- `TWIN_ONE_BASE_URL=http://127.0.0.1:8001` — URL base **sem** barra final.
- `TWIN_ONE_API_KEY` — Opcional. Se definido, o Node envia `Authorization: Bearer ...`; esta API de exemplo não obriga o header (ajuste se colocar um proxy com autenticação).
- `TWIN_ONE_TIMEOUT_MS` — Timeout das chamadas (padrão no Node: 15000 ms).

## Estrutura de pastas (resumo)

| Arquivo / pasta | Função |
|-----------------|--------|
| `api_server.py` | App FastAPI e rotas |
| `seasonal_model.py` | Inferência sazonal |
| `build_model.py` | Gera `models/seasonal_model.json` |
| `models/seasonal_model.json` | Pesos / protótipos do modelo |
| `twin_one.py` | Notebook/script sklearn (referência) |
| `requirements.txt` | Dependências da API |

## Link do Deploy

- https://twin-one.onrender.com

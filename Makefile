# One command: `make all` runs data -> train -> export -> benchmark/register -> serve -> smoke test.
UV      := uv run --extra train
COMPOSE := docker compose
SERVED   = $$(python3 -c "import json;print(json.load(open('metrics/gate_baseline.json'))['model'])")
export MLFLOW_TRACKING_URI ?= http://localhost:5050

.PHONY: all setup mlflow data train select export benchmark serve smoke gate gate-assets test lint down

all: setup mlflow data train select export benchmark serve smoke

setup:
	uv sync --extra train
	@test -f .env || (echo "API_KEYS=$$(openssl rand -hex 24)" > .env && echo "created .env with a random API key")

# MLflow tracking server + model registry on the host (SQLite metadata, local artifact store)
mlflow:
	@mkdir -p mlflow
	@curl -sf localhost:5050/health >/dev/null || (nohup $(UV) mlflow server --host 127.0.0.1 --port 5050 \
		--backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination mlflow/artifacts \
		--allowed-hosts localhost:5050,127.0.0.1:5050,host.docker.internal:5050 \
		> mlflow/server.log 2>&1 &)
	@for i in $$(seq 60); do curl -sf localhost:5050/health >/dev/null && exit 0; sleep 1; done; \
		echo "mlflow did not start, see mlflow/server.log"; exit 1

data:
	$(UV) python -m vision_mlops.data

train:
	$(UV) python -m vision_mlops.train

# picks the run to ship on the validation sequence; writes artifacts/last_run.json
select:
	$(UV) python -m vision_mlops.select_model

export:
	$(UV) python -m vision_mlops.export

benchmark:
	$(UV) python -m vision_mlops.benchmark

serve:
	$(COMPOSE) up -d --build --wait

smoke:
	$(UV) python scripts/smoke.py

gate:
	$(UV) python -m vision_mlops.gate artifacts/models/$(SERVED)

# Packs the CI gate set and the served model for a GitHub release
gate-assets:
	tar -czf artifacts/gate-set.tar.gz -C data gate
	cp artifacts/models/$(SERVED) artifacts/served.onnx

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

down:
	$(COMPOSE) down

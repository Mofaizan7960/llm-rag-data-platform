.PHONY: install data pipeline test lint eval serve ui up down clean

install:        ## install the package with dev + ui extras
	pip install -e ".[dev,ui]"

data:           ## generate synthetic helpdesk exports
	ragp generate-data

pipeline:       ## run the full pipeline
	ragp run-pipeline

test:           ## run tests offline (mock LLM, hashing embedder)
	LLM_PROVIDER=mock EMBEDDING_PROVIDER=hash pytest -o addopts="" -q

lint:
	ruff check .

eval:           ## RAG evaluation (retrieval metrics + LLM-as-judge)
	ragp evaluate

serve:          ## FastAPI on :8000
	ragp serve --reload

ui:             ## Streamlit on :8501
	streamlit run src/ragplatform/ui/app.py

up:             ## full stack in Docker
	docker compose up --build

down:
	docker compose down

clean:          ## delete the generated lakehouse
	rm -rf data

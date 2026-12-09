# Application image: pipeline CLI, FastAPI and Streamlit share one image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 1) Dependencies only (cached layer): install from pyproject with a stub package.
COPY pyproject.toml README.md ./
RUN mkdir -p src/ragplatform && touch src/ragplatform/__init__.py \
    && pip install ".[ui]" \
    && pip uninstall -y llm-rag-data-platform \
    && rm -rf src

# 2) Application code (changes often, rebuilds in seconds).
COPY src ./src
RUN pip install --no-deps .
COPY sample_data ./sample_data

# Run as an unprivileged user; /app/data is the (volume-mounted) lakehouse.
RUN useradd --create-home --uid 1000 app && mkdir -p /app/data && chown -R app:app /app
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "ragplatform.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM apache/airflow:3.4.0-python3.12

COPY --chown=airflow:root pyproject.toml README.md /opt/project/
COPY --chown=airflow:root src /opt/project/src
COPY --chown=airflow:root sample_data /opt/project/sample_data

# Pin Airflow itself so installing the project can never up/downgrade it.
RUN pip install --no-cache-dir "apache-airflow==3.4.0" /opt/project

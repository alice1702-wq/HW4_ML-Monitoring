FROM python:3.12.16-slim
WORKDIR /app
ENV POETRY_VIRTUALENVS_CREATE=false POETRY_NO_INTERACTION=1
RUN pip install --no-cache-dir poetry==2.2.1
COPY pyproject.toml poetry.lock ./
RUN poetry install --only main --no-root
COPY exporter.py ./
CMD ["python", "exporter.py", "--host", "0.0.0.0"]

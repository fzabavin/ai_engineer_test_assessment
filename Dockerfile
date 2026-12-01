FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/

RUN pip install --no-cache-dir .

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

RUN useradd --uid 1000 --create-home appuser
USER appuser

EXPOSE 30069
CMD ["uvicorn", "ai_gateway.main:app", "--host", "0.0.0.0", "--port", "30069"]

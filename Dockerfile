FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY config ./config
COPY src ./src
COPY tests ./tests
COPY README.md pyproject.toml requirements.txt ./

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).read()"

CMD ["python3", "-m", "gantry_shift_accum.cli", "serve", "--host", "0.0.0.0", "--port", "8000", "--db", "/tmp/gantry_shift.sqlite"]

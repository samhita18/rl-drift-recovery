FROM python:3.13-slim
WORKDIR /srv
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY driftrl driftrl
COPY deploy deploy
RUN useradd -m app && mkdir state && chown app state
USER app
ENV STATE_DIR=/srv/state
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "driftrl.service:app", "--host", "0.0.0.0", "--port", "8000"]

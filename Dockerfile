FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PAPERPULSE_DATA_DIR=/data HF_HOME=/cache OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.0 && pip install --no-cache-dir -r requirements.txt
COPY *.py ./
COPY benchmark ./benchmark
COPY experiments/reliability.json ./experiments/reliability.json
COPY experiments/survey_decoder.safetensors ./experiments/survey_decoder.safetensors
COPY web ./web
RUN useradd --create-home library && mkdir -p /data /cache /app/docs && chown -R library:library /data /cache /app/docs
USER library
EXPOSE 8000
CMD ["python","-m","uvicorn","api:app","--host","0.0.0.0","--port","8000"]

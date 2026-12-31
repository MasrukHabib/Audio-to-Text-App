FROM python:3.12-slim

# onnxruntime and CTranslate2 use OpenMP, which the slim image does not have.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

RUN useradd --create-home app && mkdir -p models data && chown app models data
USER app

ENV HF_HOME=/app/models/huggingface
EXPOSE 8501
HEALTHCHECK --start-period=10m CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"]

# The models are downloaded on the first start and kept in the volume.
CMD ["sh", "-c", "python download_models.py && exec streamlit run app.py --server.address=0.0.0.0"]

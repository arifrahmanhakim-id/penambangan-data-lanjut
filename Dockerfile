FROM python:3.12-slim
WORKDIR /app
COPY syarat.txt .
RUN pip install --no-cache-dir -r syarat.txt
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY kode/ kode/
COPY data/layanan/ data/layanan/
RUN useradd layanan && chown -R layanan data
USER layanan
WORKDIR /app/kode
CMD ["uvicorn", "k23_layanan:app", "--host", "0.0.0.0", "--port", "8000"]

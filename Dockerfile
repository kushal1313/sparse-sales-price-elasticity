FROM python:3.11-slim
WORKDIR /app
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY . .
# train a small model at build time if no artifacts were copied in
RUN test -f artifacts/demo/meta.json || (python -m elasticity.cli sweep --quick && cp -r artifacts_quick/. artifacts/)
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

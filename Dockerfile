# Hugging Face Spaces / Render / Railway CPU Deployment Dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1

# Hugging Face Spaces requires running as non-root UID 1000 on port 7860
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY --chown=user:user configs ./configs
COPY --chown=user:user src ./src
COPY --chown=user:user app ./app

# Create writable outputs directory so sync_outputs can pull final artifacts at startup
# (or mount pre-downloaded ./outputs/final_model in the Space/container)
RUN mkdir -p /app/outputs/final_model /app/outputs/metrics && chown -R user:user /app/outputs

USER user
EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]


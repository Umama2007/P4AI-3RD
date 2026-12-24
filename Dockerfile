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
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt

COPY --chown=user:user configs ./configs
COPY --chown=user:user src ./src
COPY --chown=user:user app ./app

# Create writable outputs directory; if pre-synced outputs exist in Space repo, copy them
RUN mkdir -p /app/outputs/final_model /app/outputs/metrics && chown -R user:user /app/outputs
COPY --chown=user:user outputs* /app/outputs/

USER user
EXPOSE 7860

# Bind dynamically to $PORT (Render / Railway) while defaulting to 7860 (Hugging Face Spaces / local)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]

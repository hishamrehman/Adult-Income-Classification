# Docker image for Hugging Face Spaces (Docker SDK).
# One container runs BOTH services:
#   * FastAPI (uvicorn) on the internal port 8000  - the model API
#   * Streamlit on port 7860 (the port Hugging Face exposes) - the web UI, which calls the API
# Build context = the folder produced by deploy/prepare_space.py (or Question_3/answer itself).
FROM python:3.13-slim

# LightGBM (the model chosen by TPOT) needs the OpenMP runtime library, which the slim image lacks.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Hugging Face runs containers as a non-root user with id 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 API_URL=http://localhost:8000
WORKDIR /home/user/app

COPY --chown=user requirements-deploy.txt .
RUN pip install --no-cache-dir --user -r requirements-deploy.txt

COPY --chown=user income_features.py start.sh ./
COPY --chown=user api ./api
COPY --chown=user app ./app
COPY --chown=user models/best_model.joblib models/model_metadata.json ./models/

EXPOSE 7860
CMD ["bash", "start.sh"]

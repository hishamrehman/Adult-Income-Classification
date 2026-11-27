#!/usr/bin/env bash
# Start the FastAPI model service in the background, wait until it answers, then start the
# Streamlit UI in the foreground (the container lives as long as Streamlit runs).
set -e
cd "$(dirname "$0")"

uvicorn api.main:app --host 0.0.0.0 --port 8000 &

for i in $(seq 1 60); do                       # wait up to 60 s for the model to load
  if python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/')" 2>/dev/null; then
    echo "API is up"; break
  fi
  sleep 1
done

exec streamlit run app/streamlit_app.py --server.port "${PORT:-7860}" --server.address 0.0.0.0 \
     --server.headless true --browser.gatherUsageStats false

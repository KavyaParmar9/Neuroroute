#!/bin/sh
# start Ollama, wait until it answers, then serve the API on the port Spaces expects
ollama serve > /tmp/ollama.log 2>&1 &
/opt/venv/bin/python - <<'PY'
import time, urllib.request
for _ in range(60):
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2); break
    except OSError:
        time.sleep(1)
PY
exec /opt/venv/bin/uvicorn server.app:app --host 0.0.0.0 --port "${PORT:-7860}"

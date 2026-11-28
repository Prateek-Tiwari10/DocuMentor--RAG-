#!/usr/bin/env bash
# Starts the API, the web page and nginx. If any of them exits, the container exits too,
# so App Service restarts it instead of serving a half-working site.
set -euo pipefail
cd /app

uvicorn documentor.api.app:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log &
streamlit run src/documentor/web/streamlit_app.py \
    --server.address 127.0.0.1 --server.port 8501 --server.headless true \
    --browser.gatherUsageStats false &
nginx -c /app/deploy/nginx.conf -g "daemon off;" &

wait -n
echo "start.sh: a process exited, stopping the container" >&2
exit 1
